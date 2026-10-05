import os, sys
import numpy as np
from scipy.optimize import minimize
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root

def r2_from_pred(y, yh):
    ss_res = np.sum((y - yh) ** 2)
    ss_tot = np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)
    return np.nan if ss_tot == 0 else 1 - ss_res / ss_tot

def fit_uvar_one_lag(X, Y):
    a = np.zeros(X.shape[1])
    for k in range(X.shape[1]):
        d = np.dot(X[:, k], X[:, k])
        a[k] = 0 if d == 0 else np.dot(X[:, k], Y[:, k]) / d
    return a

def predict_uvar(X, a):
    return X * a

def fit_mmse_stim_to_neural(U, Y, rel_sigma=0.1):
    sigma = rel_sigma * (np.max(U) - np.min(U))
    return {"U": U.copy(), "Y": Y.copy(), "sigma": max(sigma, 1e-12)}

def predict_mmse_stim_to_neural(U_test, model):
    U, Y, sigma = model["U"], model["Y"], model["sigma"]
    dist2 = np.sum((U_test[:, None, :] - U[None, :, :]) ** 2, axis=2)
    w = np.exp(-dist2 / (2 * sigma ** 2))
    return (w @ Y) / (w.sum(axis=1, keepdims=True) + 1e-12)

def fit_linear_fusion(y_ar, y_mmse, y_true):
    coef = np.zeros((y_true.shape[1], 3))
    for k in range(y_true.shape[1]):
        X = np.column_stack([y_ar[:, k], y_mmse[:, k], np.ones(y_true.shape[0])])
        coef[k], *_ = np.linalg.lstsq(X, y_true[:, k], rcond=-1)
    return {"coef": coef}

def predict_linear_fusion(y_ar, y_mmse, model):
    c = model["coef"]
    return c[:, 0][None, :] * y_ar + c[:, 1][None, :] * y_mmse + c[:, 2][None, :]

def fit_dual_rational_gated_fusion(y_ar, y_mmse, y_true, lambda_l2=1e-3):
    params = np.zeros((y_true.shape[1], 7))
    eps = 1e-8

    def gate(x): return x / (1 + np.abs(x) + eps)

    for k in range(y_true.shape[1]):
        ar, mm, yt = y_ar[:, k], y_mmse[:, k], y_true[:, k]

        def loss(p):
            wa_ar, wa_mm, ba, wb_ar, wb_mm, bb, c = p
            alpha = gate(wa_ar * ar + wa_mm * mm + ba)
            beta = gate(wb_ar * ar + wb_mm * mm + bb)
            yh = alpha * ar + beta * mm + c
            return np.mean((yt - yh) ** 2) + lambda_l2 * np.sum(p ** 2)

        params[k] = minimize(loss, np.zeros(7), method="L-BFGS-B").x

    return {"params": params}

def predict_dual_rational_gated_fusion(model, y_ar, y_mmse):
    params = model["params"]
    yhat = np.zeros_like(y_ar)
    eps = 1e-8

    def gate(x): return x / (1 + np.abs(x) + eps)

    for k in range(y_ar.shape[1]):
        wa_ar, wa_mm, ba, wb_ar, wb_mm, bb, c = params[k]
        alpha = gate(wa_ar * y_ar[:, k] + wa_mm * y_mmse[:, k] + ba)
        beta = gate(wb_ar * y_ar[:, k] + wb_mm * y_mmse[:, k] + bb)
        yhat[:, k] = alpha * y_ar[:, k] + beta * y_mmse[:, k] + c

    return yhat

def load_natural_scenes_data_and_U_old(base_data_path, br, session_id, directory_template, U_path):
    data_blocks = []

    for ci in range(10):
        directory_name = directory_template.format(ci=ci)
        path = os.path.join(
            base_data_path,
            br,
            f"session_{session_id}",
            directory_name,
            "Data.npz",
        )

        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        d = np.load(path, allow_pickle=True)["data"]

        if d.shape[0] != 11:
            raise ValueError(f"ci={ci}: expected 11 classes, got {d.shape}")

        data_blocks.append(d)
        print(f"ci={ci}, data={d.shape}, path={path}")

    data = np.concatenate(data_blocks, axis=0)
    U = np.load(U_path)

    if U.shape[:2] != data.shape[:2]:
        raise ValueError(f"U shape {U.shape} does not match data shape {data.shape}")

    print("Final data:", data.shape)
    print("Final U:", U.shape)

    return data, U

def load_natural_scenes_data_and_U(base_data_path, br, session_id, directory_template, U_path):
    data_blocks = []
    U_blocks = []

    U_all = np.load(U_path)

    for ci in range(10):
        directory_name = directory_template.format(ci=ci)
        path = os.path.join(
            base_data_path,
            br,
            f"session_{session_id}",
            directory_name,
            "Data.npz",
        )

        if not os.path.isfile(path):
            print(f"Skipping missing ci={ci}: {path}")
            continue

        d = np.load(path, allow_pickle=True)["data"]

        if d.shape[0] != 11:
            raise ValueError(f"ci={ci}: expected 11 classes, got {d.shape}")

        U_ci = U_all[11 * ci : 11 * (ci + 1)]

        if U_ci.shape[:2] != d.shape[:2]:
            raise ValueError(
                f"ci={ci}: U block {U_ci.shape} does not match data {d.shape}"
            )

        data_blocks.append(d)
        U_blocks.append(U_ci)

        print(f"Loaded ci={ci}, data={d.shape}, U={U_ci.shape}")

    if len(data_blocks) == 0:
        raise FileNotFoundError(
            f"No Data.npz files found for session_{session_id}, BR={br}"
        )

    data = np.concatenate(data_blocks, axis=0)
    U = np.concatenate(U_blocks, axis=0)

    print("Final data:", data.shape)
    print("Final U:", U.shape)

    return data, U


def run_one_repetition_metrics_both(
    data, U, path_new, iteration_id, bin_size, split_seed,
    test_size=10, rel_sigma=0.1, lambda_grid=None,
):
    path_iter = os.path.join(path_new, str(iteration_id))
    os.makedirs(path_iter, exist_ok=True)

    if lambda_grid is None:
        lambda_grid = np.array([0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e6, 1e9])

    n_classes, n_trials, n_neurons, n_time = data.shape
    n_features = U.shape[-1]

    rng = np.random.RandomState(split_seed)
    train_size = n_trials - test_size

    train = np.empty((n_classes, train_size, n_neurons, n_time))
    test = np.empty((n_classes, test_size, n_neurons, n_time))
    U_train = np.empty((n_classes, train_size, n_features))
    U_test = np.empty((n_classes, test_size, n_features))

    for c in range(n_classes):
        perm = rng.permutation(n_trials)
        te, tr = perm[:test_size], perm[test_size:]
        train[c], test[c] = data[c, tr], data[c, te]
        U_train[c], U_test[c] = U[c, tr], U[c, te]

    train = train.reshape(-1, n_neurons, n_time)
    test = test.reshape(-1, n_neurons, n_time)
    U_train = U_train.reshape(-1, n_features)
    U_test = U_test.reshape(-1, n_features)

    AR, MMSE, FUSION_LINEAR, FUSION_GATED_BEST, BEST_LAMBDA, ALL = [], [], [], [], [], []

    for s in range(n_time - 2 * bin_size + 1):
        Xin_tr = train[:, :, s:s + bin_size].sum(axis=-1)
        Xin_te = test[:, :, s:s + bin_size].sum(axis=-1)
        Y_tr = train[:, :, s + bin_size:s + 2 * bin_size].sum(axis=-1)
        Y_te = test[:, :, s + bin_size:s + 2 * bin_size].sum(axis=-1)

        mean_in = Xin_tr.mean(axis=0, keepdims=True)
        mean_out = Y_tr.mean(axis=0, keepdims=True)

        Xin_tr_c = Xin_tr - mean_in
        Xin_te_c = Xin_te - mean_in
        Y_tr_c = Y_tr - mean_out

        A = fit_uvar_one_lag(Xin_tr_c, Y_tr_c)
        y_ar_tr = predict_uvar(Xin_tr_c, A) + mean_out
        y_ar_te = predict_uvar(Xin_te_c, A) + mean_out
        AR.append(r2_from_pred(Y_te, y_ar_te))

        mmse = fit_mmse_stim_to_neural(U_train, Y_tr_c, rel_sigma)
        y_mmse_tr = predict_mmse_stim_to_neural(U_train, mmse) + mean_out
        y_mmse_te = predict_mmse_stim_to_neural(U_test, mmse) + mean_out
        MMSE.append(r2_from_pred(Y_te, y_mmse_te))

        lin = fit_linear_fusion(y_ar_tr, y_mmse_tr, Y_tr)
        y_lin_tr = predict_linear_fusion(y_ar_tr, y_mmse_tr, lin)
        y_lin_te = predict_linear_fusion(y_ar_te, y_mmse_te, lin)

        r2_lin = r2_from_pred(Y_te, y_lin_te)
        FUSION_LINEAR.append(r2_lin)

        residual = Y_tr - y_lin_tr
        r2_lams = []

        for lam in lambda_grid:
            gated = fit_dual_rational_gated_fusion(y_ar_tr, y_mmse_tr, residual, lam)
            y_res_te = predict_dual_rational_gated_fusion(gated, y_ar_te, y_mmse_te)
            r2_lams.append(r2_from_pred(Y_te, y_lin_te + y_res_te))

        r2_lams = np.array(r2_lams)
        best = np.nanargmax(r2_lams)

        FUSION_GATED_BEST.append(r2_lams[best])
        BEST_LAMBDA.append(lambda_grid[best])
        ALL.append(r2_lams)

        print(f"s={s}, linear={r2_lin:.4f}, gated={r2_lams[best]:.4f}, lambda={lambda_grid[best]}")

    np.save(os.path.join(path_iter, "AR.npy"), np.array(AR))
    np.save(os.path.join(path_iter, "MMSE.npy"), np.array(MMSE))
    np.save(os.path.join(path_iter, "FUSION_LINEAR.npy"), np.array(FUSION_LINEAR))
    np.save(os.path.join(path_iter, "FUSION_GATED_BEST.npy"), np.array(FUSION_GATED_BEST))
    np.save(os.path.join(path_iter, "BEST_LAMBDA.npy"), np.array(BEST_LAMBDA))
    np.save(os.path.join(path_iter, "FUSION_GATED_ALL_LAMBDAS.npy"), np.array(ALL))
    np.save(os.path.join(path_iter, "LAMBDA_GRID.npy"), np.array(lambda_grid))

def main():

    session_id = int(sys.argv[1])
    br = sys.argv[2]
    directory_template = sys.argv[3]

    bin_size = int(sys.argv[4])
    iteration_id = int(sys.argv[5])

    base_data_path = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/"
    save_root = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_natural_scenes/linear_nonlinear_PCA_5PCs/"
    U_path = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/U.npy"
    
    data, U = load_natural_scenes_data_and_U(
        base_data_path,
        br,
        session_id,
        directory_template,
        U_path,
    )
    data = data[:, :, :, 249 - 50 : 249 + 300]
    path_new = os.path.join(save_root, br, f"session_{session_id}", f"bin_{bin_size}")
    os.makedirs(path_new, exist_ok=True)

    #np.save(os.path.join(path_new, "U_CONCATENATED.npy"), U)

    run_one_repetition_metrics_both(
        data=data,
        U=U,
        path_new=path_new,
        iteration_id=iteration_id,
        bin_size=bin_size,
        split_seed=10 * iteration_id,
        test_size=10,
        rel_sigma=0.1,
    )

if __name__ == "__main__":
    main()
