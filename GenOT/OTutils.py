import os
import sys
import contextlib
import numpy as np
import ot
import anndata as ad
import torch
import warnings
warnings.filterwarnings("ignore")
# Keep POT's warning when an EMD solve stops at its iteration cap: the transport plan is then not optimal.
# Raise numItermaxEmd, or use block_size in interpolate_barycenter.
warnings.filterwarnings("default", message="numItermax reached before optimality")
from scipy.sparse import issparse, csr_matrix
from scipy.spatial import distance_matrix, cKDTree


def compute_spatial_barycenter(adata1, adata2, weight1=0.5, alpha=0.5,
                               num_barycenters=5000,
                               max_iter=10, tol=1e-1, numItermaxEmd=100000):
    """
    Compute fused Gromov-Wasserstein spatial barycenter with optimized initialization and structure matrix construction.

    Parameters:
        adata1, adata2: AnnData objects containing spatial coordinates (obsm['spatial'])
        weight1: float (0-1), weight for dataset 1 in barycenter computation
        alpha: float (0-1), balance parameter between structure (Cs) and features (Ys)
        num_barycenters: int, number of points in target barycenter
        max_iter: int, maximum iterations for optimization
        tol: float, convergence threshold
        numItermaxEmd: int, iteration cap of every EMD solve inside FGW (POT default 100000). From a few
            thousand cells per slice on, solves can stop at the default cap before the optimum and POT warns
            "numItermax reached before optimality"; raise it, or use interpolate_barycenter with block_size.

    Returns:
        tuple: (spatial_bary, transport_plans) - Spatial coordinates of the computed
               barycenter, and a list of optimal transport plans.
    """

    # 1. Data extraction and validation
    Ys = [
        adata1.obsm['spatial'].astype(np.float64),
        adata2.obsm['spatial'].astype(np.float64)
    ]

    Cs = [
        distance_matrix(adata1.obsm['spatial'], adata1.obsm['spatial']),
        distance_matrix(adata2.obsm['spatial'], adata2.obsm['spatial'])
    ]

    # 2. Initialization
    np.random.seed(0)
    init_Y = np.random.randn(num_barycenters, Ys[0].shape[1])
    init_C = distance_matrix(init_Y, init_Y)

    # 3. Compute barycenter using Fused Gromov-Wasserstein
    Y_bary, C_bary, log = ot.gromov.fgw_barycenters(
        N=num_barycenters,
        Ys=Ys,
        Cs=Cs,
        ps=None,
        p=None,
        lambdas=[weight1, 1 - weight1],
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        init_C=init_C,
        init_X=init_Y,
        stop_criterion='barycenter',
        verbose=True,
        log=True,
        numItermaxEmd=numItermaxEmd
    )

    spatial_bary = Y_bary
    transport_plans = log['T']  # Extract the transport plans

    return spatial_bary, transport_plans


def compute_emb_barycenter(adata1, adata2, weight1=0.5, alpha=0.5,
                           num_barycenters=5000,
                           max_iter=10, tol=1e-1, numItermaxEmd=100000):
    """
    Compute fused Gromov-Wasserstein barycenter embeddings for two datasets.

    Args:
        adata1, adata2: AnnData objects containing biological data
        weight1: Weight (0-1) for the first dataset in barycenter computation
        alpha: Trade-off parameter (0-1) between structure and feature alignment
               (0 = pure Gromov-Wasserstein, 1 = pure Wasserstein)
        num_barycenters: Number of points in the barycenter
        max_iter: Maximum number of iterations for optimization
        tol: Tolerance threshold for convergence
        numItermaxEmd: Iteration cap of every EMD solve inside FGW (see compute_spatial_barycenter)

    Returns:
        Y_bary: Numpy array of fused barycenter embeddings
    """

    # Extract embeddings from both datasets and convert to float64 for numerical stability
    Ys = [
        adata1.obsm['emb'].astype(np.float64),
        adata2.obsm['emb'].astype(np.float64)
    ]

    # Compute pairwise distance matrices for each dataset's embeddings
    Cs = [
        distance_matrix(adata1.obsm['emb'].astype(np.float64), adata1.obsm['emb'].astype(np.float64)),
        distance_matrix(adata2.obsm['emb'].astype(np.float64), adata2.obsm['emb'].astype(np.float64))
    ]

    # Initialize random barycenter embeddings and distance matrix for optimization
    np.random.seed(0)  # Seed for reproducibility
    init_Y = np.random.randn(num_barycenters, Ys[0].shape[1])  # Random initial embeddings
    init_C = distance_matrix(init_Y, init_Y)  # Initial distance matrix

    # Compute fused Gromov-Wasserstein barycenter using POT library
    Y_bary, C_bary, log = ot.gromov.fgw_barycenters(
        N=num_barycenters,
        Ys=Ys,
        Cs=Cs,
        ps=None,  # Use uniform distribution for input datasets
        p=None,  # Use uniform distribution for barycenter
        lambdas=[weight1, 1 - weight1],  # Dataset weights
        alpha=alpha,  # Structure-feature tradeoff
        max_iter=max_iter,
        tol=tol,
        init_C=init_C,  # Initial distance matrix
        init_X=init_Y,  # Initial embeddings
        stop_criterion='barycenter',  # Stopping criterion type
        verbose=True,  # Print progress
        log=True,  # Return optimization log
        numItermaxEmd=numItermaxEmd  # Iteration cap of the EMD solves inside FGW
    )
    transport_plans = log['T']
    return Y_bary, transport_plans


def compute_transport_plan_lp(X, barycenter):
    """
    Compute optimal transport plan using Linear Programming (Earth Mover's Distance).

    Parameters:
    X (np.ndarray): Source dataset coordinates (n_points_X, dim)
    barycenter (np.ndarray): Target barycenter coordinates (n_points_barycenter, dim)

    Returns:
    np.ndarray: Optimal transport plan matrix (n_points_X, n_points_barycenter)
    """
    n_points_X = X.shape[0]
    n_points_barycenter = barycenter.shape[0]

    # Uniform distributions for source and target
    a = np.ones(n_points_X) / n_points_X  # Source distribution
    b = np.ones(n_points_barycenter) / n_points_barycenter  # Target distribution

    # Compute pairwise Euclidean distance cost matrix
    cost_matrix = ot.dist(X, barycenter)

    # Solve optimal transport problem using EMD
    transport_plan = ot.emd(a, b, cost_matrix)

    return transport_plan


def compute_cost_matrix(P1b_s, P1b_z, P2b_s, P2b_z):
    """
    Compute the cost matrix generated from the transport plan.
    Returns a 2D cost matrix where each element represents the cost between spatial coordinates and embedded coordinates.
    """
    # Calculate pairwise Euclidean distances between two 2D transport plans
    cost_matrix_spatial = ot.dist(P1b_s, P1b_z)
    cost_matrix_embedding = ot.dist(P2b_s, P2b_z)

    # Combine spatial cost and embedding cost to return the final cost matrix
    cost_matrix = cost_matrix_spatial + cost_matrix_embedding

    return cost_matrix


def compute_optimal_matching(Xb_s, Xb_e, cost_matrix, numItermaxEmd=100000):
    """
    Find optimal embedding indices matching spatial coordinates.

    Parameters:
    Xb_s (np.ndarray): Spatial barycenter coordinates (n_points, spatial_dim)
    Xb_e (np.ndarray): Embedding barycenter coordinates (n_points, embed_dim)
    cost_matrix (np.ndarray): Precomputed cost matrix
    numItermaxEmd (int): Iteration cap of the EMD solve (POT default 100000)

    Returns:
    np.ndarray: Optimal embedding indices for each spatial point
    """
    n_src = Xb_s.shape[0]
    n_tgt = Xb_e.shape[0]

    # Uniform distributions
    a = np.ones(n_src) / n_src  # Source distribution
    b = np.ones(n_tgt) / n_tgt  # Target distribution

    # Compute optimal transport plan
    transport_plan = ot.emd(a, b, cost_matrix, numItermax=numItermaxEmd)

    # Find max-weight connections for embedding matching
    optimal_embed_indices = np.argmax(transport_plan, axis=1)

    return optimal_embed_indices


def update_embedding_barycenter(Xb_s, Xb_e, s_transport_plans, e_transport_plans, numItermaxEmd=100000):
    """
    Update embedding barycenter through iterative optimal transport alignment.

    Parameters:
    Xb_s (np.ndarray): Current spatial barycenter
    Xb_e (np.ndarray): Current embedding barycenter
    s_transport_plans (list): Transport plans from spatial barycenter to each dataset
    e_transport_plans (list): Transport plans from embedding barycenter to each dataset
    numItermaxEmd (int): Iteration cap of the matching EMD solve (POT default 100000)

    Returns:
    np.ndarray: Updated embedding barycenter
    """


    P1b_s = s_transport_plans[0]  # spatial bary -> Dataset1
    P2b_s = s_transport_plans[1]  # spatial bary -> Dataset2

    P1b_z = e_transport_plans[0]  # embed bary -> Emb1
    P2b_z = e_transport_plans[1]  # embed bary -> Emb2

    # Calculate combined cost matrix
    cost_matrix = compute_cost_matrix(P1b_s, P1b_z, P2b_s, P2b_z)
    # Find optimal matches
    embed_matches = compute_optimal_matching(Xb_s, Xb_e, cost_matrix, numItermaxEmd=numItermaxEmd)

    # Update barycenters using matches
    updated_embed_bary = Xb_e[embed_matches, :]

    return updated_embed_bary


def _partition_blocks(xy1, xy2, block_size, random_state=0, min_frac=0.1):
    """
    Cut two aligned slices into paired spatial blocks.

    k-means on the pooled xy coordinates of both slices gives K = round((n1 + n2) / (2 * block_size)) centres;
    every cell goes to its nearest centre, so block k of slice 1 and block k of slice 2 cover the same area.
    A block with fewer than max(5, min_frac * block_size) cells on either side is merged into the nearest block.

    Returns:
        list of (idx1, idx2): cell indices of every block in slice 1 and slice 2
    """
    from sklearn.cluster import KMeans
    n1, n2 = len(xy1), len(xy2)
    K = max(1, int(round((n1 + n2) / (2.0 * block_size))))
    if K == 1:
        return [(np.arange(n1), np.arange(n2))]
    km = KMeans(n_clusters=K, n_init=3, random_state=random_state).fit(np.vstack([xy1, xy2]))
    cen = km.cluster_centers_.copy()
    alive = np.ones(K, bool)
    min_side = max(5, int(min_frac * block_size))
    while True:
        ids = np.flatnonzero(alive)
        tree = cKDTree(cen[ids])
        a1 = ids[tree.query(xy1)[1]]
        a2 = ids[tree.query(xy2)[1]]
        c1 = np.bincount(a1, minlength=K)
        c2 = np.bincount(a2, minlength=K)
        small = [k for k in ids if min(c1[k], c2[k]) < min_side]
        if not small or len(ids) == 1:
            break
        # merge the smallest block into its nearest block: drop its centre and move the other centre
        # to the mean of both blocks
        k = min(small, key=lambda q: min(c1[q], c2[q]))
        others = ids[ids != k]
        j = others[np.argmin(((cen[others] - cen[k]) ** 2).sum(1))]
        cen[j] = np.vstack([xy1[(a1 == k) | (a1 == j)], xy2[(a2 == k) | (a2 == j)]]).mean(0)
        alive[k] = False
    return [(np.flatnonzero(a1 == k), np.flatnonzero(a2 == k)) for k in np.flatnonzero(alive)]


def _allocate_points(blocks, weight1, num_barycenters):
    """Split num_barycenters over blocks in proportion to weight1 * n1k + (1 - weight1) * n2k (largest remainder)."""
    raw = np.array([weight1 * len(i1) + (1 - weight1) * len(i2) for i1, i2 in blocks], dtype=np.float64)
    raw = raw / raw.sum() * num_barycenters
    nbk = np.floor(raw).astype(int)
    rest = int(num_barycenters - nbk.sum())
    if rest > 0:
        nbk[np.argsort(-(raw - nbk))[:rest]] += 1
    return nbk


def _block_barycenter(kind, X1, X2, num_barycenters, weight1, alpha, max_iter, tol, numItermaxEmd):
    """compute_spatial_barycenter (kind 'spatial') or compute_emb_barycenter (kind 'emb') on one block pair."""
    fn = compute_spatial_barycenter if kind == 'spatial' else compute_emb_barycenter
    a1 = ad.AnnData(np.zeros((len(X1), 0), dtype=np.float32), obsm={kind: X1})
    a2 = ad.AnnData(np.zeros((len(X2), 0), dtype=np.float32), obsm={kind: X2})
    with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):  # FGW prints its iterations
        Xb, plans = fn(a1, a2, weight1=weight1, alpha=alpha, num_barycenters=num_barycenters,
                       max_iter=max_iter, tol=tol, numItermaxEmd=numItermaxEmd)
    return Xb, [csr_matrix(P) for P in plans]  # plans have about n nonzeros


def _init_block_worker():
    # one thread per worker process; the parallelism is over blocks
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def _run_blocks(tasks, n_jobs):
    if n_jobs == 1:
        return [_block_barycenter(*t) for t in tasks]
    if sys.platform.startswith('linux'):
        # fork: workers inherit the imported modules, so GenOT is not imported again in every worker
        import multiprocessing as mp
        with mp.get_context('fork').Pool(n_jobs, initializer=_init_block_worker) as pool:
            return pool.starmap(_block_barycenter, tasks, chunksize=1)
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(_block_barycenter)(*t) for t in tasks)


def interpolate_barycenter(adata1, adata2, num_barycenters, weight1=0.5, alpha=0.5,
                           max_iter=10, tol=1e-1, block_size=None, n_jobs=-1,
                           numItermaxEmd=100000, random_state=0):
    """
    Interpolated cells between two aligned slices: spatial barycenter, embedding barycenter and their matching,
    i.e. compute_spatial_barycenter -> compute_emb_barycenter -> update_embedding_barycenter in one call.

    block_size=None runs the three functions on the whole slices, exactly as in Tutorial 6. Dense FGW needs
    n x n matrices, and with about 10,000 cells or more per slice it takes over an hour per pair of slices.

    block_size=m cuts both slices into spatial blocks of about m cells per slice (k-means on the pooled xy
    coordinates, so the slices must share one coordinate frame, e.g. after PASTE2_align_spatial_data) and runs
    the same three functions inside every pair of blocks, in parallel. Block k gets
    weight1 * n1k + (1 - weight1) * n2k of the num_barycenters points (largest remainder, so the total is exact),
    which keeps the local cell density. m = 500 is a good default: with 10,000-20,000 cells per slice the OT
    step takes under a minute on 32 cores, and every EMD inside a block is solved to optimality.

    Parameters:
        adata1, adata2: AnnData with obsm['spatial'] and obsm['emb'] (after DualEncoder.train_encoder)
        num_barycenters: int, number of interpolated cells
        weight1: float (0-1), weight of adata1 (1 - t for an interpolation at fraction t from adata1 to adata2)
        alpha: float (0-1), FGW trade-off between structure and features
        max_iter, tol: FGW barycenter iterations and tolerance
        block_size: int or None, target cells per slice per block; None for the dense computation
        n_jobs: int, worker processes for the blocks (-1: all CPUs)
        numItermaxEmd: int, iteration cap of every EMD solve (POT default 100000)
        random_state: int, seed of the k-means partition

    Returns:
        tuple: (Xb_s, Xb_e) - spatial coordinates (num_barycenters, 2) and embeddings (num_barycenters, d) of the
               interpolated cells; Xb_e goes to the Decoder.
    """
    if block_size is None:
        Xb_s, s_plans = compute_spatial_barycenter(adata1, adata2, weight1=weight1, alpha=alpha,
                                                   num_barycenters=num_barycenters, max_iter=max_iter, tol=tol,
                                                   numItermaxEmd=numItermaxEmd)
        Xb_e, e_plans = compute_emb_barycenter(adata1, adata2, weight1=weight1, alpha=alpha,
                                               num_barycenters=num_barycenters, max_iter=max_iter, tol=tol,
                                               numItermaxEmd=numItermaxEmd)
        Xb_e = update_embedding_barycenter(Xb_s, Xb_e, s_plans, e_plans, numItermaxEmd=numItermaxEmd)
        return Xb_s, Xb_e

    xy1 = np.asarray(adata1.obsm['spatial'], dtype=np.float64)
    xy2 = np.asarray(adata2.obsm['spatial'], dtype=np.float64)
    emb1 = np.asarray(adata1.obsm['emb'], dtype=np.float64)
    emb2 = np.asarray(adata2.obsm['emb'], dtype=np.float64)
    blocks = _partition_blocks(xy1, xy2, block_size, random_state=random_state)
    nbk = _allocate_points(blocks, weight1, num_barycenters)
    order = sorted((k for k in range(len(blocks)) if nbk[k] > 0), key=lambda q: -nbk[q])  # largest blocks first
    # stage 1: the spatial and the embedding barycenter of every block, all in parallel
    tasks = []
    for k in order:
        i1, i2 = blocks[k]
        tasks.append(('spatial', xy1[i1], xy2[i2], int(nbk[k]), weight1, alpha, max_iter, tol, numItermaxEmd))
        tasks.append(('emb', emb1[i1], emb2[i2], int(nbk[k]), weight1, alpha, max_iter, tol, numItermaxEmd))
    if n_jobs is None or n_jobs < 1:
        from joblib import cpu_count
        n_jobs = cpu_count()
    n_jobs = max(1, min(n_jobs, len(tasks)))
    print(f'Chunked OT: {len(blocks)} blocks, {min(len(b[0]) for b in blocks)}-{max(len(b[0]) for b in blocks)} '
          f'and {min(len(b[1]) for b in blocks)}-{max(len(b[1]) for b in blocks)} cells per block, '
          f'{n_jobs} processes')
    res = _run_blocks(tasks, n_jobs)
    # stage 2: match the two barycenters inside every block (update_embedding_barycenter)
    out = {}
    for j, k in enumerate(order):
        Xb_s, s_plans = res[2 * j]
        Xb_e, e_plans = res[2 * j + 1]
        Xb_e = update_embedding_barycenter(Xb_s, Xb_e, [P.toarray() for P in s_plans],
                                           [P.toarray() for P in e_plans], numItermaxEmd=numItermaxEmd)
        out[k] = (Xb_s, Xb_e)
    keep = sorted(out)
    return np.vstack([out[k][0] for k in keep]), np.vstack([out[k][1] for k in keep])


def create_mapped_adata(
        source_adata: ad.AnnData,
        target_adata: ad.AnnData,
        spatial_key: str = 'spatial',
        threshold_denominator: float = 2.0
) -> ad.AnnData:
    """
    Create a minimal mapped AnnData containing only X, spatial coords, obs, and var

    Parameters:
        source_adata (AnnData): Source dataset with expression data
        target_adata (AnnData): Target dataset with spatial coordinates
        spatial_key (str): Key name for spatial coordinates (default: 'spatial')
        threshold_denominator (float): Denominator used to compute threshold for zeroing values.
            Threshold per gene is `max_expression / denominator` (default: 2.0).
            Must be greater than 0.

    Returns:
        AnnData: New adata with:
            - X: Mapped expression matrix
            - obsm[spatial_key]: Target spatial coordinates
            - obs: Target observation metadata
            - var: Source variable metadata

    Example:
        mapped_adata = create_mapped_adata(adata1, adata3)
        mapped_adata = create_mapped_adata(adata1, adata3, threshold_denominator=3.0)
    """
    if threshold_denominator <= 0:
        raise ValueError("threshold_denominator must be greater than 0")

    # Compute transport plan
    transport_plan = compute_transport_plan_lp(
        source_adata.obsm[spatial_key],
        target_adata.obsm[spatial_key]
    )

    # Normalize transport matrix
    transport_plan = transport_plan / transport_plan.sum(axis=1, keepdims=True)

    # Matrix projection handling sparse/dense
    if issparse(source_adata.X):
        mapped_X = transport_plan.T @ source_adata.X.toarray()
    else:
        mapped_X = transport_plan.T @ source_adata.X

    thresholds = mapped_X.max(axis=0) / threshold_denominator

    for i, threshold in enumerate(thresholds):
        mapped_X[:, i][mapped_X[:, i] < threshold] = 0

    mapped_X[mapped_X < 0] = 0

    return ad.AnnData(
        X=mapped_X,
        obs=target_adata.obs.copy(),
        var=source_adata.var.copy(),
        obsm={spatial_key: target_adata.obsm[spatial_key].copy()},
        uns={},
        obsp={},
        layers={}
    )
