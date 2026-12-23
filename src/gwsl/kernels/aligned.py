"""The binned likelihood of the aligned-spin waveforms (IMRPhenomD, IMRPhenomD_NRTidalv2, IMRPhenomNSBH and
IMRPhenomXAS_NRTidalv3) as a compiled kernel (``likelihood/aligned.h``)."""
import jax
import jax.numpy as jnp
import numpy as np

from ..calibration import SHIFT_MAX as CALIBRATION_SHIFT_MAX
from ..coordinates import SHIFT_MAX
from ..relbin import EPSILON, single_precision_tables
from ..share import shareable
from .library import register

WAVEFORMS = {"IMRPhenomD": 0, "IMRPhenomD_NRTidalv2": 1, "IMRPhenomNSBH": 2,
             "IMRPhenomXAS_NRTidalv3": 3}                       # the waveform attribute of the kernel
PARAMETERS = ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "ra", "dec", "psi", "t_c"]
TARGET = "gwsl_likelihood"
FAST = "gwsl_fast_likelihood"       # the same likelihood on the GPU in the fast form (the CPU has only that form)
SCALARS = ["inv_scale", "f_ref", "df", "gmst"]   # the attributes that the density and the stages take as an array


def _edge_weights(linear_free):
    """The weight of each edge in the linear-free shift times 2 pi: the shift is the slope of the weighted
    least-squares fit of the phase difference at the centres of the bins, sum_b w_b x_b (dphi_b + dphi_b+1) / 2, with
    w_b x_b = weight_b (f_b - mean f) / sum_b weight_b (f_b - mean f)^2, which is a sum over the edges."""
    w = np.asarray(linear_free["weights"], float)
    w = w / w.sum()
    x = np.asarray(linear_free["f_centres"], float)
    x_c = x - np.sum(w * x)
    per_bin = w * x_c / np.sum(w * x_c ** 2)
    out = np.zeros(len(per_bin) + 1)
    out[:-1] += 0.5 * per_bin
    out[1:] += 0.5 * per_bin
    return out


def _powers(f, widths, waveform):
    """The powers of the frequencies of the edges that the fast forms use (``fill_powers`` in ``tables.h``)."""
    f = np.asarray(f, float)
    fourth = f ** (5.78 / 3) if waveform == "IMRPhenomXAS_NRTidalv3" else f ** 0.75
    return np.stack([f, np.log(f), np.cbrt(f), 1 / np.cbrt(f), fourth, f ** (-7 / 6), 1 / f,
                     np.append(1 / np.asarray(widths, float), 0.0)], axis=1).astype(np.float32)


class CompiledLikelihood:
    """The binned likelihood of a fiducial as a compiled kernel (see ``binned_likelihood``).

    Called with a dictionary of physical parameters (scalars, or arrays under ``jax.vmap``), it returns the log
    likelihood, like the functions of ``gwsl.relbin``. ``with_shift`` takes the parameters with the arrival time
    before the linear-free shift, and returns the log likelihood at the shifted time together with the shift.
    """

    prefix = "gwsl"                 # the handlers of the density and the stages: gwsl_density, gwsl_de_stage, ...

    def __init__(self, arrays, attributes, n_bins, linear_free):
        register()
        self.arrays, self.attributes, self.n_bins, self.linear_free = arrays, attributes, n_bins, linear_free
        # the density and the stages take the numbers of the fiducial and of the event (1 / the scale of the fiducial,
        # f_ref, df and gmst) as an argument rather than attributes, and the tables on the device, so that their calls
        # are compiled once for all the stages and events with the same shapes
        scalars = [attributes[k] for k in SCALARS]
        self.stage_arrays = [jnp.asarray(a) for a in arrays] + [jnp.asarray(np.array(scalars, np.float32))]
        self.stage_attributes = {**{k: v for k, v in attributes.items() if k not in SCALARS},
                                 "shift_max": np.float32(SHIFT_MAX)}
        self.fast = None                # the arrays and attributes of the fast form
        if jax.default_backend() == "gpu":
            edges, widths, variances = (np.asarray(arrays[i]) for i in (0, 1, 5))
            waveform = {i: name for name, i in WAVEFORMS.items()}[int(attributes["waveform"])]
            seen = np.flatnonzero(edges[:, 1] > 0)
            n_active = int(seen[-1]) + 1 if len(seen) and seen[-1] > 0 else len(edges)
            self.fast = ([*arrays, _powers(edges[:, 0], widths, waveform)],
                         {**attributes, "n_active": np.int32(n_active), "variance_values": variances.ravel()})
        # The attributes of a call are part of its code. The two that change with the data are taken out of them, so that a
        # program can take the data as arguments (``gwsl.share``): the scale of the fiducial goes into the inverse amplitudes
        # at the edges, and the sidereal time into the right ascension, as the response only depends on their difference
        self.target, call_arrays, call_attributes = (TARGET, arrays, attributes) if self.fast is None else (FAST, *self.fast)
        edges = np.array(call_arrays[0], np.float32)
        edges[:, 1] *= attributes["inv_scale"]
        self.call_arrays = [edges, *call_arrays[1:]]
        self.call_attributes = {**call_attributes, "inv_scale": np.float32(1), "gmst": np.float32(0)}
        self.gmst = np.float32(attributes["gmst"])

    def _call(self, points, arrays, shift_max):
        out = jax.ShapeDtypeStruct((points.shape[0],), jnp.float32)
        call = jax.ffi.ffi_call(self.target, (out, out), vmap_method="sequential")
        return call(points, *arrays, **self.call_attributes, shift_max=np.float32(shift_max))

    def _point(self, shift_max):
        """The likelihood of one point as a function of its parameters (12,), such that ``jax.vmap`` makes it one
        call of the kernel for the whole batch."""

        @jax.custom_batching.custom_vmap
        def point(x, arrays):
            log_l, shift = self._call(x[None], arrays, shift_max)
            return log_l[0], shift[0]

        @point.def_vmap
        def _(axis_size, in_batched, x, arrays):
            if not in_batched[0]:
                x = jnp.broadcast_to(x, (axis_size,) + x.shape)
            return self._call(x, arrays, shift_max), (True, True)

        return lambda x: point(x, [jnp.asarray(a) for a in self.call_arrays])

    def _vector(self, p):
        """The parameters of a point as the row of the kernel (the deformabilities are zero for black holes)."""
        dtype = jnp.result_type(*p.values())
        p = {**p, "ra": jnp.asarray(p["ra"], jnp.float32) - self.gmst}
        return jnp.stack([jnp.asarray(p.get(k, 0.0), jnp.float32) for k in PARAMETERS]), dtype

    def __call__(self, p):
        x, dtype = self._vector(p)
        return self._point(0.0)(x)[0].astype(dtype)

    def with_shift(self, p):
        x, dtype = self._vector(p)
        log_l, shift = self._point(SHIFT_MAX)(x)
        return log_l.astype(dtype), shift.astype(dtype)


def binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon=EPSILON, df_max=None,
                      waveform="IMRPhenomD", calibration=None):
    """The likelihood of ``gwsl.relbin.float32_binned_likelihood`` (with the same arguments) as a compiled kernel, on
    the platform on which JAX runs it, for the waveforms of ``WAVEFORMS``."""
    if waveform not in WAVEFORMS:
        raise NotImplementedError(f"no compiled likelihood for {waveform}")
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    t = single_precision_tables(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon, df_max, waveform,
                                calibration)
    a_0 = t["a_0"]
    edges = np.stack([t["f_edges"], np.where(a_0 > 0, 1 / np.where(a_0 > 0, a_0, 1), 0), t["phi_0"],
                      _edge_weights(t["linear_free"])], axis=1)
    bins = np.stack([np.stack([y["A0"].real, y["A0"].imag, y["A1"].real, y["A1"].imag, y["B0"], y["B1"], y["B2"]],
                              axis=1) for y in (t["bins"][det] for det in detectors)])
    geometry = np.stack([np.concatenate([d.tensor.ravel(), d.vertex, [t["t_0"][d.name]]]) for d in t["detectors"]])
    n_bins, n_det = len(t["widths"]), len(detectors)
    if calibration is None:
        basis, variances = np.zeros((n_det, n_bins, 0)), np.zeros((n_det, 2, 0))
    else:
        basis = np.stack(t["bases"])
        variances = t["sigma2"].reshape(n_det, 2, -1)
    arrays = [np.ascontiguousarray(a, np.float32) for a in
              (edges, t["widths"], bins, geometry, basis, variances, QNMData_fRD, QNMData_fdamp)]
    f_e = t["f_edges"]
    attributes = {"f_ref": np.float32(f_ref), "df": np.float32(f_e[1] - f_e[0]), "gmst": np.float32(t["gmst"]),
                  "inv_scale": np.float32(1 / t["scale"]), "calibration_shift_max": np.float32(CALIBRATION_SHIFT_MAX),
                  "waveform": np.int32(WAVEFORMS[waveform])}
    return CompiledLikelihood(arrays, attributes, n_bins, t["linear_free"])


shareable(CompiledLikelihood, static=("call_attributes",),
          unused=("arrays", "attributes", "fast", "linear_free", "stage_arrays", "stage_attributes"))
