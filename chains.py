"""Chain handling and convergence diagnostics for PyStan 3 fits.
PyStan 3 returns draws flattened draw-major: fit[name][..., j] with j = draw * num_chains + chain.
split(x, nch) turns the last axis into (chain, draw)."""
import numpy as np, arviz as az

def split(x, nch):
    n = x.shape[-1] // nch
    return np.moveaxis(x.reshape(*x.shape[:-1], n, nch), -1, -2)      # (..., chain, draw)

def diagnostics(fit, nch, skip=('log_lik', 'pred_rating', 'lp_held', 'mean_post')):
    """Largest split R-hat and smallest bulk and tail ESS over all model parameters (generated quantities in `skip` excluded)."""
    fr = fit.to_frame()
    cols = [c for c in fr.columns if not c.endswith('__') and not any(c.startswith(s) for s in skip)]
    v = fr[cols].values; n = v.shape[0] // nch
    arr = np.transpose(v.reshape(n, nch, len(cols)), (1, 0, 2))        # chain, draw, param
    keep = arr.reshape(-1, len(cols)).std(0) > 0
    ds = az.convert_to_dataset({'x': arr[:, :, keep]})
    r = np.asarray(az.rhat(ds)['x']); eb = np.asarray(az.ess(ds)['x']); et = np.asarray(az.ess(ds, method='tail')['x'])
    names = np.array(cols)[keep]
    return dict(n_params=int(keep.sum()), max_rhat=float(np.nanmax(r)), worst_param=str(names[np.nanargmax(r)]),
                min_ess_bulk=float(np.nanmin(eb)), min_ess_tail=float(np.nanmin(et)),
                divergences=int(fr['divergent__'].sum()), max_treedepth=int(fr['treedepth__'].max()))
