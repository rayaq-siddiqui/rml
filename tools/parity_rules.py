"""Which framework names are one capability, and which are out of scope.

A capability is an area and a key. The area comes from the namespace (AREAS); the key is the last
part of the name without case, underscores, version suffixes and in-place marks, after SYNONYMS.
Areas in SHARED use one pool of keys, because the frameworks file the same operation in different
places: torch.linalg.det, torch.det and tf.linalg.det are one capability.
"""

import re

SHARED = ("linalg", "fft", "signal", "nn", "losses", "image", "special", "ops")

# The first matching prefix wins, so the longer ones come first.
AREAS = [(prefix, area) for area, prefixes in {
    "distributions": ["torch.distributions", "jax.scipy.stats"],
    "init": ["torch.nn.init", "torch.nn.utils.init", "jax.nn.initializers", "tf.keras.initializers",
             "tf.initializers", "tf.compat.v1.initializers", "tf.random_normal_init",
             "tf.random_uniform_init", "tf.constant_initializer", "tf.ones_initializer",
             "tf.zeros_initializer"],
    "schedules": ["torch.optim.lr_scheduler", "torch.optim.swa_utils",
                  "tf.keras.optimizers.schedules"],
    "optim": ["torch.optim", "tf.keras.optimizers", "tf.optimizers",
              "jax.example_libraries.optimizers", "jax.scipy.optimize", "tf.compat.v1.train.Ada",
              "torch.distributed.optim"],
    "pruning": ["torch.nn.utils.prune"],
    "parametrize": ["torch.nn.utils.parametr", "torch.nn.utils.spectral_norm",
                    "torch.nn.utils.weight_norm"],
    "flex_attention": ["torch.nn.attention"],
    "modules": ["torch.nn.modules.module", "torch.nn.modules.container", "torch.nn.modules.lazy",
                "torch.nn.parameter", "torch.nn.Module", "torch.__future__", "tf.Module",
                "tf.keras.Model", "tf.keras.models", "tf.keras.Sequential", "tf.keras.tree"],
    "losses": ["torch.nn.modules.loss", "tf.keras.losses", "tf.losses"],
    "metrics": ["tf.keras.metrics", "tf.metrics", "jax.scipy.stats.contingency"],
    "text": ["tf.strings", "tf.keras.preprocessing.text", "tf.keras.layers.TextVectorization",
             "tf.keras.layers.Hashing", "tf.keras.layers.StringLookup"],
    "image": ["tf.image", "jax.image", "tf.keras.preprocessing.image", "tf.keras.utils.image",
              "tf.keras.layers.Random", "tf.keras.visualization"],
    "models": ["tf.keras.applications", "tf.keras.datasets", "torch.hub", "tf.keras.wrappers"],
    "training": ["tf.keras.callbacks", "tf.keras.distillation", "tf.estimator",
                 "tf.keras.optimizers.experimental"],
    "precision": ["torch.amp", "torch.cpu.amp", "tf.keras.mixed_precision", "tf.keras.dtype",
                  "torch.autocast", "torch.GradScaler"],
    "quant": ["torch.ao", "torch.quantization", "tf.quantization", "tf.keras.quantizers"],
    "lite": ["tf.lite"],
    "fx": ["torch.fx"],
    "compile": ["torch.compiler", "torch.compile", "jax.jit", "jax.stages", "jax.extend",
                "torch._dynamo", "tf.function", "tf.autograph", "tf.xla", "tf.mlir",
                "tf.graph_util", "tf.Graph", "tf.keras.Function", "jax.make_jaxpr",
                "jax.eval_shape", "jax.disable_jit", "jax.experimental.xla_metadata"],
    "export": ["torch.export", "torch.onnx", "jax.export", "tf.saved_model", "tf.keras.export",
               "jax.experimental.serialize_executable", "torch.package"],
    "distributed": ["torch.distributed", "torch.nn.parallel", "torch.ops.symm_mem",
                    "tf.distribute", "tf.keras.distribution", "tf.experimental.dtensor",
                    "jax.distributed", "jax.sharding", "jax.experimental.multihost_utils",
                    "jax.experimental.mesh_utils", "jax.make_mesh", "jax.set_mesh",
                    "jax.shard_map", "jax.smap", "jax.pmap", "torch.multiprocessing",
                    "torch.futures", "jax.lax.p", "tf.train.Cluster", "torch.numa"],
    "autograd": ["torch.autograd.profiler", "torch.autograd", "torch.func.", "jax.grad",
                 "jax.value_and_grad", "jax.jac", "jax.hessian", "jax.jvp", "jax.vjp", "jax.vmap",
                 "jax.linear", "jax.custom_", "jax.checkpoint", "jax.closure_convert",
                 "jax.fwd_and_bwd", "jax.ad_checkpoint", "jax.experimental.jet", "jax.test_util",
                 "tf.GradientTape", "tf.autodiff", "tf.custom_gradient", "tf.gradients",
                 "tf.hessians", "tf.recompute_grad", "tf.stop_gradient", "tf.no_gradient",
                 "tf.RegisterGradient", "tf.UnconnectedGradients", "torch.no_grad",
                 "torch.enable_grad", "torch.set_grad", "torch.is_grad", "torch.inference",
                 "torch.is_inference", "torch.utils.checkpoint"],
    "pytree": ["jax.tree", "jax.flatten_util", "tf.nest", "torch.utils._pytree", "torch.utils.pytree"],
    "data": ["torch.utils.data", "tf.data", "tf.io", "tf.lookup", "tf.queue", "tf.keras.utils",
             "tf.feature_column", "tf.audio", "tf.keras.preprocessing"],
    "io": ["torch.serialization", "torch.save", "torch.load", "tf.train", "tf.keras.saving",
           "torch.utils.swap"],
    "logging": ["torch.utils.tensorboard", "tf.summary", "torch.monitor"],
    "profile": ["torch.profiler", "tf.profiler", "jax.profiler", "torch.utils.benchmark",
                "torch.utils.bottleneck", "tf.test.Benchmark", "jax.monitoring"],
    "debug": ["tf.debugging", "jax.debug", "jax.experimental.checkify", "tf.errors", "jax.errors",
              "torch.overrides", "jax.experimental.key_reuse", "tf.test", "torch.testing",
              "tf.config", "tf.version", "tf.sysconfig", "torch.__config__", "torch.backends",
              "torch.utils.module_tracker", "torch.utils.flop"],
    "extend": ["torch.library", "torch.utils.cpp_extension", "jax.ffi", "tf.load", "tf.types",
               "jax.experimental.custom_partitioning", "torch.utils.jit", "torch.utils.dlpack",
               "jax.dlpack", "tf.experimental.dlpack", "jax.pure_callback", "tf.py_function",
               "tf.numpy_function", "jax.experimental.io_callback"],
    "sparse": ["torch.sparse", "jax.experimental.sparse", "tf.sparse", "tf.SparseTensor",
               "tf.IndexedSlices", "tf.raw_ops.Sparse", "jax.scipy.sparse"],
    "ragged": ["torch.nested", "tf.ragged", "tf.Ragged", "torch.masked", "tf.raw_ops.Ragged"],
    "random": ["torch.random", "jax.random", "tf.random", "tf.keras.random", "torch.quasirandom",
               "torch.Generator", "jax.experimental.random", "torch.rand", "torch.bernoulli",
               "torch.normal", "torch.multinomial", "torch.poisson", "torch.manual_seed",
               "torch.seed", "torch.initial_seed", "torch.Tensor.normal_", "torch.Tensor.uniform_",
               "torch.Tensor.bernoulli", "torch.Tensor.multinomial", "torch.Tensor.cauchy_",
               "torch.Tensor.exponential_", "torch.Tensor.geometric_",
               "torch.Tensor.log_normal_", "torch.Tensor.random_", "torch.get_rng_state", "torch.set_rng_state",
               "tf.raw_ops.Random", "tf.raw_ops.Stateless", "tf.raw_ops.Stateful", "jax.numpy.random"],
    "dtypes": ["tf.dtypes", "jax.dtypes", "torch.finfo", "torch.iinfo", "torch.dtype"],
    "linalg": ["torch.linalg", "jax.numpy.linalg", "jax.scipy.linalg", "jax.lax.linalg",
               "tf.linalg", "tf.keras.ops.linalg"],
    "fft": ["torch.fft", "jax.numpy.fft", "jax.scipy.fft"],
    "signal": ["torch.signal", "tf.signal", "jax.scipy.signal"],
    "special": ["torch.special", "jax.scipy.special", "tf.math.special"],
    "nn": ["torch.nn", "jax.nn", "tf.nn", "tf.keras.layers", "tf.keras.activations",
           "tf.keras.regularizers", "tf.keras.constraints", "jax.example_libraries.stax",
           "tf.keras.Layer", "tf.keras.Input", "torch.poisson_nll_loss"],
    "refs": ["jax.ref"],
}.items() for prefix in prefixes]
AREAS.sort(key=lambda entry: -len(entry[0]))

SYNONYMS = {
    "subtract": "sub", "multiply": "mul", "divide": "div", "truedivide": "div", "truediv": "div",
    "realdiv": "div", "floordiv": "floordivide", "negative": "neg", "absolute": "abs",
    "complexabs": "abs", "power": "pow", "floatpower": "pow", "greaterthan": "greater",
    "gt": "greater", "ge": "greaterequal", "lt": "less", "le": "lessequal", "eq": "equal",
    "ne": "notequal", "concatenate": "cat", "concat": "cat", "expanddims": "unsqueeze",
    "permute": "transpose", "permutedims": "transpose", "matrixtranspose": "mt",
    "reducesum": "sum", "reducemean": "mean", "reducemax": "amax", "reducemin": "amin",
    "reduceprod": "prod", "reduceall": "all", "reduceany": "any", "reducelogsumexp": "logsumexp",
    "reducestd": "std", "reducevariance": "var", "variance": "var", "arccos": "acos",
    "arccosh": "acosh", "arcsin": "asin", "arcsinh": "asinh", "arctan": "atan",
    "arctan2": "atan2", "arctanh": "atanh", "erfinverse": "erfinv", "lgamma": "gammaln",
    "logit": "logit", "invert": "bitwisenot", "maximum": "maximum", "remainder": "remainder",
    "mod": "remainder", "floormod": "remainder", "clipbyvalue": "clamp", "clip": "clamp",
    "matmul": "matmul", "batchmatmul": "matmul", "mm": "matmul", "bmm": "matmul",
    "broadcastto": "expand", "tileop": "tile", "stopgradient": "detach", "conjugate": "conj",
    "swapaxes": "transposetwoaxes", "swapdims": "transposetwoaxes", "moveaxis": "movedim",
    "matrixinverse": "inv", "inverse": "inv", "matrixdeterminant": "det",
    "logmatrixdeterminant": "slogdet", "selfadjointeig": "eigh", "triangularsolve":
    "solvetriangular", "matrixtriangularsolve": "solvetriangular", "matrixsolve": "solve",
    "matrixsolvels": "lstsq", "bandpart": "matrixbandpart", "expm": "matrixexp",
    "matrixexponential": "matrixexp", "swish": "silu", "hardswish": "hardsilu",
    "maxpooling1d": "maxpool1d", "relun": "relun", "biasadd": "biasadd",
    "conv1dtranspose": "convtranspose1d", "conv2dtranspose": "convtranspose2d",
    "conv3dtranspose": "convtranspose3d", "softmaxcrossentropywithlogits": "crossentropyloss",
    "sparsesoftmaxcrossentropywithlogits": "crossentropyloss", "crossentropy": "crossentropyloss",
    "categoricalcrossentropy": "crossentropyloss",
    "sparsecategoricalcrossentropy": "crossentropyloss", "binarycrossentropy": "bceloss",
    "binarycrossentropywithlogits": "bcewithlogitsloss",
    "sigmoidcrossentropywithlogits": "bcewithlogitsloss", "meansquarederror": "mseloss",
    "mse": "mseloss", "meanabsoluteerror": "l1loss", "mae": "l1loss", "kldivergence": "kldivloss",
    "kldiv": "kldivloss", "kld": "kldivloss", "huber": "huberloss", "ctc": "ctcloss",
    "nll": "nllloss", "cosinesimilarity": "cosinesimilarity",
    "scaleddotproductattention": "dotproductattention", "multiheadattention":
    "multiheadattention", "multiheadattentionforward": "multiheadattention",
    "sqrtn": "sqrtn", "populationcount": "bitwisecount", "bitcount": "bitwisecount",
    "leftshift": "bitwiseleftshift", "rightshift": "bitwiserightshift", "lshift":
    "bitwiseleftshift", "rshift": "bitwiserightshift", "land": "logicaland", "lor": "logicalor",
    "iszero": "iszero", "asarray": "tensor", "array": "tensor", "converttotensor": "tensor",
    "astensor": "tensor", "tensorshape": "size", "shape": "size", "arange": "arange",
    "range": "arange", "linspace": "linspace", "topkv": "topk", "innertopk": "topk",
    "randn": "normal", "rand": "uniform", "randperm": "permutation", "shuffle": "permutation",
    "categorical": "multinomial", "stddev": "std", "glorotnormal": "xaviernormal",
    "glorotuniform": "xavieruniform", "henormal": "kaimingnormal", "heuniform":
    "kaiminguniform", "truncatednormal": "truncnormal", "randomnormal": "normal",
    "randomuniform": "uniform", "dense": "linear", "globalmaxpool1d": "globalmaxpool1d",
}

SYNONYMS |= {
    "initialseed": "manualseed", "setseed": "manualseed", "seed": "manualseed",
    "loggamma": "loggamma", "logistic": "sigmoid", "psi": "digamma", "besseli0": "i0",
    "besseli0e": "i0e", "besseli1": "i1", "besseli1e": "i1e", "modifiedbesseli0": "i0",
    "modifiedbesseli1": "i1", "besselk0": "k0", "modifiedbesselk0": "k0", "besselk1": "k1",
    "modifiedbesselk1": "k1", "besselk0e": "k0e", "scaledmodifiedbesselk0": "k0e",
    "besselk1e": "k1e", "scaledmodifiedbesselk1": "k1e", "lbeta": "betaln", "betainc": "betainc",
    "mv": "matmul", "clampmin": "clamp", "clampmax": "clamp", "ger": "outer", "orgqr":
    "householderproduct", "pinverse": "pinv", "msort": "sort", "fix": "trunc", "rint": "round",
    "around": "round", "expandas": "expand", "viewas": "view", "reshapeas": "reshape",
    "moduleload": "loadstatedict", "nelement": "numel", "ndimension": "dim", "rank": "dim",
    "ndim": "dim", "logcumsumexp": "cumulativelogsumexp", "cumlogsumexp": "cumulativelogsumexp",
    "booleanmask": "maskedselect", "sgn": "sign", "rem": "fmod", "truncatemod": "fmod",
    "iota": "arange", "fromnumpy": "tensor", "makendarray": "tensor", "constant": "tensor",
    "rnntanh": "rnn", "rnnrelu": "rnn", "rnntanhcell": "rnncell", "rnnrelucell": "rnncell",
    "simplernn": "rnn", "simplernncell": "rnncell", "rnnbase": "rnn", "lrn":
    "localresponsenorm", "shiftleft": "bitwiseleftshift", "shiftrightarithmetic":
    "bitwiserightshift", "shiftrightlogical": "bitwiserightshift", "l2normalize": "normalize",
    "divmod": "divmod", "crosscorrelation": "correlate", "blockdiagonal": "blockdiag",
    "diagpart": "diagonal", "matrixdiagpart": "diagonal", "tensordiagpart": "diagonal",
    "matrixdiag": "diagembed", "tensordiag": "diag", "setdiag": "diagonalscatter",
    "matrixsetdiag": "diagonalscatter", "chosolve": "choleskysolve", "clipgradvalue":
    "clipgradvalue", "statelesstruncatednormal": "truncnormal", "parameterizedtruncatednormal":
    "truncnormal", "cast": "to", "astype": "to", "convertelementtype": "to", "eager": "eager",
    "convertconv2dweightmemoryformat": "convertconvweightmemoryformat",
    "convertconv3dweightmemoryformat": "convertconvweightmemoryformat", "gathernd": "gathernd",
    "digitize": "bucketize", "searchsorted": "searchsorted", "where": "where", "select": "select",
    "averagepool": "avgpool", "upsamplingnearest2d": "interpolate", "upsamplingbilinear2d":
    "interpolate", "upsamplenearest": "interpolate", "upsamplebilinear": "interpolate",
    "upsample": "interpolate", "softmax2d": "softmax", "unitnorm": "unitnorm",
    "additiveattention": "additiveattention", "isfinite": "isfinite", "listdiff": "setdiff1d",
    "poissonnll": "poissonnllloss", "statelesscategorical": "multinomial", "randomshuffle":
    "permutation", "randint": "randint", "randomuniformint": "randint", "randomintegers": "randint",
    "const": "tensor", "mirrorpad": "pad", "padv": "pad", "deepcopy": "clone", "copy": "clone",
    "identity": "identity", "fft2d": "fft2", "fft3d": "fftn", "fftnd": "fftn", "ifft2d": "ifft2",
    "ifft3d": "ifftn", "ifftnd": "ifftn", "rfft2d": "rfft2", "rfft3d": "rfftn", "rfftnd": "rfftn",
    "irfft2d": "irfft2", "irfft3d": "irfftn", "irfftnd": "irfftn", "inversestft": "istft",
    "hannwindow": "hann", "hammingwindow": "hamming", "blackmanwindow": "blackman",
    "bartlettwindow": "bartlett", "kaiserwindow": "kaiser", "scan": "scan", "foldl": "foldl",
    "whileloop": "whileloop", "while": "whileloop", "statelesswhile": "whileloop", "if": "cond",
    "statelessif": "cond", "switchcase": "switch", "case": "switch",
}

# Rewrites of the key, in order, before SYNONYMS.
REWRITES = [(re.compile(pattern), text) for pattern, text in [
    (r"pooling(?=\dd$)", "pool"), (r"averagepool", "avgpool"), (r"padding(?=\dd$)", "pad"),
    (r"normalization$", "norm"), (r"^lazy(?=\w+\dd$|linear$)", ""),
    (r"^(batchnorm|instancenorm)\dd$", r"\1"), (r"^upsampling\dd$", "interpolate"),
]]
# The same, for the low-level TensorFlow operations only.
RAW_REWRITES = [(re.compile(pattern), text) for pattern, text in [
    (r"^experimental", ""), (r"^stateless(random)?(?!if$|while$)", ""), (r"^random(?!shuffle)", ""),
    (r"^batch(?=matrix|cholesky|fft|ifft|selfadjoint|svd)", ""), (r"^resourcesparseapply", "apply"),
    (r"^(resource|sparse)(?=apply)", ""), (r"^resource(?=gather|scatter)", ""),
    (r"^apply(?!ada$)", ""), (r"variableop$", ""), (r"^fused(?=batchnorm)", ""),
    (r"native$", ""), (r"^mutable(dense)?hashtable.*", "mutablehashtable"), (r"^anonymous", ""),
    (r"^lookuptable\w*", "mutablehashtable"), (r"^boostedtrees\w*", "boostedtrees"),
]]
RAW_AREAS = [(re.compile(pattern), area) for pattern, area in [
    (r"Dataset|Iterator|Queue|Reader|Barrier|MemoryCache|HashTable|LookupTable|Table|Example|"
     r"Csv|CSV|File|RecordInput|Staging|^(Un)?[Ss]tage|MapStage|Multi[Dd]evice", "data"),
    (r"BoostedTrees|Boosted|KMeans|KMC", "classical"),
    (r"^(Resource)?(Sparse)?Apply", "optim"), (r"Summary", "logging"),
    (r"Jpeg|Png|Gif|Bmp|JXL|Jxl|WebP|Image|BoundingBox|NonMaxSuppression|Resize|Crop|Adjust",
     "image"),
    (r"FFT", "fft"), (r"SparseTensor|^Sparse|CSRSparse|Sparse$", "sparse"), (r"^Ragged", "ragged"),
    (r"Collective|^Send|^Recv|CrossReplica", "distributed"), (r"^Debug|CheckNumerics", "debug"),
    (r"String|UnicodeD|UnicodeE|UnicodeS|UnicodeT|NGrams|Regex|Substr|Base64", "text"),
    (r"Quantize|FakeQuant|Requantiz", "quant"), (r"Wav|Mfcc|AudioSpec", "signal"),
    (r"^(Tensor(List|Map|Array)|Stack|EmptyTensor)", "tensorlist"),
    (r"^(Random|Stateless(?!If|While)|Stateful|ParameterizedTruncated|Multinomial)|SeedGenerator",
     "random"),
]]

DEVICE = "device support"
OUT_OF_SCOPE = [(re.compile(pattern), reason) for pattern, reason in [
    (r"^torch\.(cuda|xpu|mtia|mps|accelerator)\b", DEVICE),
    (r"^torch\.backends\.(cuda|cudnn|cusparselt|kleidiai|miopen|mps)\b", DEVICE),
    (r"^torch\.ops\.symm_mem|^torch\.(cudnn_|miopen_|utils\.hipify)", DEVICE),
    (r"^torch\.compiler\.cudagraph", DEVICE),
    (r"^torch\.Tensor\.(cuda|is_cuda|xpu|mtia|ipu|hpu)$", DEVICE),
    (r"^torch\.autograd\.profiler\.(emit_nvtx|emit_itt|load_nvprof|parse_nvprof)", DEVICE),
    (r"^torch\.library\.(triton_op|wrap_triton)", DEVICE),
    (r"^jax\.experimental\.pallas|^jax\.extend\.pallas", DEVICE),
    (r"^tf\.(compat\.v1\.)?tpu|\.TPU|^tf\.raw_ops\.(\w*TPU|\w*Cudnn|Nccl|Xla|Collective\w*Nccl)", DEVICE),
    (r"^tf\.raw_ops\.\w*(Infeed|Outfeed)", DEVICE),
    (r"^tf\.keras\.\w*\.?CuDNN", DEVICE),
]]
# jax.scipy.stats has one module per distribution, with functions such as logpdf in it.
DISTRIBUTIONS = {"norm": "normal", "expon": "exponential", "geom": "geometric", "gennorm":
                 "generalizednormal", "lognorm": "lognormal", "nbinom": "negativebinomial",
                 "betabinom": "betabinomial", "binom": "binomial", "vonmises": "vonmises",
                 "multivariate_normal": "multivariatenormal", "invgamma": "inversegamma",
                 "gumbel_r": "gumbel", "truncnorm": "truncatednormal", "t": "studentt"}
# Classes whose methods are the API: each public method counts as a name.
MEMBERS = {
    "pytorch": ["torch.nn.Module", "torch.optim.Optimizer"],
    "jax": ["jax.Array"],
    "tensorflow": ["tf.Tensor", "tf.Variable", "tf.data.Dataset", "tf.keras.Model",
                   "tf.keras.layers.Layer", "tf.keras.optimizers.Optimizer", "tf.GradientTape"],
}
LEGACY = "TensorFlow 1 API, which TensorFlow keeps only so that old programs run"


def area_of(name):
    path = re.sub(r"^tf\.compat\.v[12]\.", "tf.", name)
    if path.startswith("tf.raw_ops."):
        for pattern, area in RAW_AREAS:
            if pattern.search(path[len("tf.raw_ops."):]):
                return area
    if out_of_scope(name):
        return "device"
    for prefix, area in AREAS:
        if path.startswith(prefix):
            return area
    return "ops"


def key_of(name, owner_is_class):
    """The capability key; a member of a class other than a tensor keeps the class name."""
    parts = name.split(".")
    leaf = parts[-1]
    raw = ".raw_ops." in name
    if name.startswith("jax.scipy.stats.") and len(parts) == 5:
        return DISTRIBUTIONS.get(parts[3], parts[3].replace("_", ""))
    if raw:
        leaf = re.sub(r"V\d+$", "", leaf)
    if re.match(r"torch\.\w+_copy$", name):
        leaf = leaf[: -len("_copy")]
    key = re.sub(r"[^a-z0-9]", "", leaf.lower()) or leaf
    if area_of(name) == "init":
        key = re.sub(r"(initializer|init)$", "", key) or key
    for pattern, text in REWRITES + RAW_REWRITES * raw:
        key = pattern.sub(text, key) or key
    if not (key == "constant" and area_of(name) != "ops"):
        key = SYNONYMS.get(key, key)
    if owner_is_class and not re.search(r"\b(Tensor|Array|Variable)$", ".".join(parts[:-1])):
        return re.sub(r"[^a-z0-9]", "", parts[-2].lower()) + "." + key
    return key


def capability(name, owner_is_class=False):
    area = area_of(name)
    return area, key_of(name, owner_is_class)


def out_of_scope(name):
    for pattern, reason in OUT_OF_SCOPE:
        if pattern.search(name):
            return reason
    return None
