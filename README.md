## VapourSynth Zig Image Process

``pip install vapoursynth-vszip``

[READ THE DOCS](https://github.com/dnjulek/vapoursynth-zip/wiki)

**AviSynth+:** the same filters build as an AviSynth+ plugin with `zig build -Doptimize=fast -Davisynth=true` (`avszip_<Filter>` functions, bit-exact with vszip). Prebuilt Windows DLLs (SSE2/AVX2/AVX-512) are in each release's `avszip-<version>-x86_64-windows.zip`. See [src/avisynth/README.md](src/avisynth/README.md).

# FILTERS
- [AdaptiveBinarize](https://github.com/dnjulek/vapoursynth-zip/wiki/AdaptiveBinarize): based on [OpenCV's Adaptive Thresholding](https://docs.opencv.org/5.x/d7/d4d/tutorial_py_thresholding.html).
- [AdaptiveGrainMask](https://github.com/dnjulek/vapoursynth-zip/wiki/AdaptiveGrainMask): Luma-adaptive grain mask, port of kageru's [adaptivegrain](https://github.com/Irrational-Encoding-Wizardry/adaptivegrain).
- [BilateralDirect](https://github.com/dnjulek/vapoursynth-zip/wiki/BilateralDirect): Direct 2D spatial-range bilateral filter with multi-ring circular disk schedule and optional joint `ref` clip (8–16-bit int, `f16`, `f32`).
- [BilateralDither](https://github.com/dnjulek/vapoursynth-zip/wiki/BilateralDither): Port of `Dither_bilateral16` from [AviSynth's Dither tools](http://avisynth.nl/index.php/Dither_tools#Dither_bilateral16).
- [BilateralRecursive](https://github.com/dnjulek/vapoursynth-zip/wiki/BilateralRecursive): A faster version of [VapourSynth-Bilateral](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-Bilateral).
- [BM3D](https://github.com/dnjulek/vapoursynth-zip/wiki/BM3D): CPU port of [BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA).
- [BoxBlur](https://github.com/dnjulek/vapoursynth-zip/wiki/BoxBlur): A faster version of [std.BoxBlur](https://www.vapoursynth.com/doc/functions/video/boxblur.html).
- [Butteraugli](https://github.com/dnjulek/vapoursynth-zip/wiki/Butteraugli): Image metric [Butteraugli](https://github.com/libjxl/libjxl/tree/main/lib/jxl/butteraugli), port of libjxl's.
- [Checkmate](https://github.com/dnjulek/vapoursynth-zip/wiki/Checkmate): Spatial and temporal dot crawl reducer [from AviSynth](https://github.com/tp7/checkmate).
- [CLAHE](https://github.com/dnjulek/vapoursynth-zip/wiki/CLAHE): Contrast Limited Adaptive Histogram Equalization [from OpenCV](https://docs.opencv.org/5.x/d5/daf/tutorial_py_histogram_equalization.html).
- [ColorMap](https://github.com/dnjulek/vapoursynth-zip/wiki/ColorMap): A port of the [OpenCV ColorMap](https://docs.opencv.org/5.x/d3/d50/group__imgproc__colormap.html).
- [CombMask](https://github.com/dnjulek/vapoursynth-zip/wiki/CombMask): Port of CombMask [from AviSynth](http://avisynth.nl/index.php/CombMask).
- [CombMaskMT](https://github.com/dnjulek/vapoursynth-zip/wiki/CombMaskMT): Port of MTCombMask [from AviSynth](http://avisynth.nl/index.php/MTCombMask).
- [Compress](https://github.com/dnjulek/vapoursynth-zip/wiki/Compress): Adds MPEG-2 / JPEG compression artifacts (8x8 DCT quantization round-trip).
- [DebandF3K](https://github.com/dnjulek/vapoursynth-zip/wiki/DebandF3K): A faster version of [neo_f3kdb](https://github.com/HomeOfAviSynthPlusEvolution/neo_f3kdb) with float support.
- [DebandPlacebo](https://github.com/dnjulek/vapoursynth-zip/wiki/DebandPlacebo): Multi-iteration libplacebo-style radial debanding with grain and 4 dithering modes (8–16-bit int, `f16`, `f32`).
- [DFTTest](https://github.com/dnjulek/vapoursynth-zip/wiki/DFTTest): 2D/3D frequency-domain denoiser (pure-Zig SIMD CPU port of [vs-dfttest2](https://github.com/AmusementClub/vs-dfttest2)).
- [Dither](https://github.com/dnjulek/vapoursynth-zip/wiki/Dither): Bit-depth conversion with dithering, port of [fmtconv](https://gitlab.com/EleonoreMizo/fmtconv/)'s `bitdepth` plus [zimg](https://github.com/sekrit-twc/zimg) modes.
- [EEDI3](https://github.com/dnjulek/vapoursynth-zip/wiki/EEDI3): Edge-directed interpolation, more than twice as fast as [eedi3m](https://github.com/HomeOfAviSynthPlusEvolution/EEDI3).
- [ImageRead](https://github.com/dnjulek/vapoursynth-zip/wiki/ImageRead): Load image using [Zig Image library](https://github.com/zigimg/zigimg).
- [Limiter](https://github.com/dnjulek/vapoursynth-zip/wiki/Limiter): A faster version of [core.std.Limiter](https://www.vapoursynth.com/doc/functions/video/limiter.html).
- [LimitFilter](https://github.com/dnjulek/vapoursynth-zip/wiki/LimitFilter): Performs a soft-limiting between two clips to limit the difference of filtering while avoiding artifacts.
- [MosquitoNR](https://github.com/dnjulek/vapoursynth-zip/wiki/MosquitoNR): Port from AviSynth's [MosquitoNR](http://avisynth.nl/index.php/MosquitoNR).
- [NLMeans](https://github.com/dnjulek/vapoursynth-zip/wiki/NLMeans): Non-local means denoiser, CPU port of [KNLMeansCL](https://github.com/Khanattila/KNLMeansCL) (same arguments and results).
- [NNEDI3](https://github.com/dnjulek/vapoursynth-zip/wiki/NNEDI3): Neural-network edge-directed interpolation (overflow-proof 14-bit INT16-HQ predictor by default with optional exact FP32 mode matching [znedi3](https://github.com/sekrit-twc/znedi3)).
- [PackRGB](https://github.com/dnjulek/vapoursynth-zip/wiki/PackRGB): Planar to interleaved RGB filter.
- [PlaneAverage](https://github.com/dnjulek/vapoursynth-zip/wiki/PlaneAverage): Vapoursynth [PlaneStats](https://www.vapoursynth.com/doc/functions/video/planestats.html) with threshold.
- [PlaneMinMax](https://github.com/dnjulek/vapoursynth-zip/wiki/PlaneMinMax): Vapoursynth [PlaneStats](https://www.vapoursynth.com/doc/functions/video/planestats.html) with threshold.
- [RFS](https://github.com/dnjulek/vapoursynth-zip/wiki/RFS): Replace frames plugin.
- [SSIMULACRA2](https://github.com/dnjulek/vapoursynth-zip/wiki/SSIMULACRA2): Image metric [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2).
- [Tonemap](https://github.com/dnjulek/vapoursynth-zip/wiki/Tonemap): HDR tone and gamut mapping (HDR10/HLG to SDR, HDR10 or HLG), a CPU port of [vs-placebo](https://github.com/Lypheo/vs-placebo)'s Tonemap ([libplacebo](https://code.videolan.org/videolan/libplacebo)'s color mapping) with deterministic peak detection.
- [WNNM](https://github.com/dnjulek/vapoursynth-zip/wiki/WNNM): Weighted Nuclear Norm Minimization denoiser, a dependency-free port of [VapourSynth-WNNM](https://github.com/WolframRhodium/VapourSynth-WNNM).
- [XPSNR](https://github.com/dnjulek/vapoursynth-zip/wiki/XPSNR): Image metric [XPSNR](https://github.com/fraunhoferhhi/xpsnr).
