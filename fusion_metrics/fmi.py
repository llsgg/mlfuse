"""Fast-FMI, the seventh column of SIBA Table 1.

Haghighat & Razian, "Fast-FMI: non-reference image fusion metric", AICT 2014,
following Haghighat et al., Computers and Electrical Engineering 37(5), 2011.

The metric slides a window over the image and, in each window, treats the
normalised feature values as a discrete distribution. The joint distribution
of source and fusion is not counted from data -- a few dozen samples would not
support a full histogram -- but constructed by Nelsen's simplified copula:
interpolate between the Frechet upper (or lower) bound and the independent
product, with the mixing weight set so that the copula reproduces the Pearson
correlation actually observed between the two marginals. The window score is
the normalised mutual information 2*MI/(H_a + H_f), averaged over the two
sources and then over all windows, so it lands in [0, 1].

w is the window side, so the default w=3 is a 3x3 window of nine samples. The
reference reads as though w were a radius -- it sets l = (2w+1)^2 and writes
into an (m-2w, n-2w) map -- but it first does w = floor(w/2), so w=3 becomes
radius 1 and l becomes 9. Worth stating because acting on the first reading
gives a 7x7 window that costs twenty times as much per image and changes the
value: 0.398 to 0.445 on the first MSRS pair.

This returns about 0.40 on fused MSRS images. Values near 0.90 are printed for
FMI_pixel elsewhere in the literature, which is a difference of convention
between toolboxes, not something to chase: the comparison standard here is the
official weights run through this same code, never a number printed in a
paper.

The reference implementation is four nested loops per window and a 640x480
frame has about 307000 windows, each carrying an 81-term double sum; run as
written in Python that is hours per image. Here every window is evaluated at
once and the 9x9 grids are formed by broadcasting, in chunks sized to keep the
intermediate arrays small enough to stay in cache-friendly memory. The result
is the same arithmetic, not an approximation of it.
"""
import numpy as np
from scipy.fftpack import dctn
from scipy.ndimage import sobel, generic_gradient_magnitude

# Windows evaluated per batch. Each carries several (chunk, 9, 9) float64
# intermediates, so this trades a few tens of megabytes against loop overhead.
_CHUNK = 32768


def _windows(x, w):
    """Every w x w window of x, flattened, as a (num_windows, w*w) view."""
    m, n = x.shape
    s0, s1 = x.strides
    view = np.lib.stride_tricks.as_strided(
        x, shape=(m - w + 1, n - w + 1, w, w), strides=(s0, s1, s0, s1))
    return view.reshape(-1, w * w)


def _to_pdf(sub):
    """Per-window rescale to [0,1] then normalise to sum one.

    A window whose values are all equal carries no information about where
    anything is; the reference replaces it with a flat window, which after
    normalisation is the uniform distribution.
    """
    lo = sub.min(axis=1, keepdims=True)
    hi = sub.max(axis=1, keepdims=True)
    flat = hi <= lo
    scaled = np.where(flat, 1.0, (sub - lo) / np.where(flat, 1.0, hi - lo))
    return scaled / scaled.sum(axis=1, keepdims=True)


def _second_difference(g):
    """Mixed second difference of g over the last two axes, zero-padded.

    The reference spells out four cases -- corner, two edges and the interior
    -- which together are exactly this, with g taken as zero outside the grid.
    """
    p = np.zeros((g.shape[0], g.shape[1] + 1, g.shape[2] + 1), dtype=g.dtype)
    p[:, 1:, 1:] = g
    return p[:, 1:, 1:] - p[:, :-1, 1:] - p[:, 1:, :-1] + p[:, :-1, :-1]


def _entropy(p):
    return -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0).sum(-1)


def _nfmi_chunk(a_sub, f_sub):
    """Normalised mutual information of each window pair."""
    a_pdf, f_pdf = _to_pdf(a_sub), _to_pdf(f_sub)
    l = a_pdf.shape[1]
    a_cdf, f_cdf = np.cumsum(a_pdf, axis=1), np.cumsum(f_pdf, axis=1)

    at = a_pdf - a_pdf.mean(axis=1, keepdims=True)
    ft = f_pdf - f_pdf.mean(axis=1, keepdims=True)
    num = (at * ft).sum(axis=1)
    den = np.sqrt((at * at).sum(axis=1) * (ft * ft).sum(axis=1))
    c = np.where((num == 0) | (den == 0), 0.0, num / np.where(den == 0, 1.0, den))

    # Population moments of the index under each marginal, as the reference
    # defines them: the support is 1..l, not the feature values.
    idx = np.arange(1, l + 1, dtype=np.float64)
    def sd(p):
        e1 = (idx * p).sum(axis=1)
        e2 = (idx * idx * p).sum(axis=1)
        return np.sqrt(np.maximum(e2 - e1 * e1, 0.0))
    a_sd, f_sd = sd(a_pdf), sd(f_pdf)

    fc = f_cdf[:, :, None]
    ac = a_cdf[:, None, :]
    prod = fc * ac
    upper = 0.5 * (fc + ac - np.abs(fc - ac))
    lower = 0.5 * (fc + ac - 1.0 + np.abs(fc + ac - 1.0))

    # The copula weight is the observed correlation divided by the correlation
    # the extreme copula would produce, so it is one when the marginals are as
    # dependent as they can be and zero when they are independent.
    def weight(bound):
        cov = (bound - prod).sum(axis=(1, 2))
        scale = f_sd * a_sd
        ok = (c != 0) & (scale > 0) & (cov != 0)
        corr = np.where(ok, cov / np.where(scale > 0, scale, 1.0), 1.0)
        return np.where(ok, c / corr, 0.0)

    pos = c >= 0
    mix = np.where(pos, weight(upper), weight(lower))[:, None, None]
    bound = np.where(pos[:, None, None], upper, lower)
    indep = f_pdf[:, :, None] * a_pdf[:, None, :]
    jpdf = mix * _second_difference(bound) + (1.0 - mix) * indep

    joint = _entropy(jpdf.reshape(jpdf.shape[0], -1))
    # c < 0 with a degenerate copula weight leaves the reference summing
    # nothing at all, which is the independent case; the formula above already
    # gives that, so no special branch is needed.
    h_a, h_f = _entropy(a_pdf), _entropy(f_pdf)
    mi = h_a + h_f - joint
    tot = h_a + h_f
    out = np.where((mi == 0) | (tot == 0), 0.0,
                   2.0 * mi / np.where(tot == 0, 1.0, tot))
    # A window the fusion copied verbatim is perfectly informative about its
    # source whatever the copula says.
    return np.where((a_sub == f_sub).all(axis=1), 1.0, out)


def analysis_fmi(ima, imb, imf, feature="none", w=3):
    ima, imb, imf = (np.ascontiguousarray(x, dtype=np.float64)
                     for x in (ima, imb, imf))

    if feature == "none":
        a_feat, b_feat, f_feat = ima, imb, imf
    elif feature == "gradient":
        a_feat, b_feat, f_feat = (generic_gradient_magnitude(x, sobel)
                                  for x in (ima, imb, imf))
    elif feature == "edge":
        a_feat, b_feat, f_feat = (np.double(sobel(x) > w)
                                  for x in (ima, imb, imf))
    elif feature == "dct":
        a_feat, b_feat, f_feat = (dctn(x, type=2, norm="ortho")
                                  for x in (ima, imb, imf))
    else:
        raise ValueError("feature must be one of 'none', 'gradient', 'edge', "
                         "'dct'")

    a_win, b_win, f_win = (_windows(x, w) for x in (a_feat, b_feat, f_feat))

    total, count = 0.0, 0
    for s in range(0, a_win.shape[0], _CHUNK):
        e = s + _CHUNK
        af = _nfmi_chunk(a_win[s:e], f_win[s:e])
        bf = _nfmi_chunk(b_win[s:e], f_win[s:e])
        total += float((af + bf).sum()) / 2.0
        count += af.shape[0]
    return total / count
