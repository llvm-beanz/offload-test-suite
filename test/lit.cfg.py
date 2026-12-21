# -*- Python -*-

# Configuration file for the 'lit' test runner.

import os
import sys
import re
import platform
import subprocess
import yaml

import lit.util
import lit.formats
from lit.llvm import llvm_config
from lit.llvm.subst import FindTool
from lit.llvm.subst import ToolSubst

# name: The name of this test suite.
config.name = "OffloadTest-" + config.offloadtest_suite

# testFormat: The test format to use to interpret tests.
config.test_format = lit.formats.ShTest()

# suffixes: A list of file extensions to treat as test files. This is overriden
# by individual lit.local.cfg files in the test subdirectories.
config.suffixes = [".test", ".yaml"]

# excludes: A list of directories to exclude from the testsuite. The 'Inputs'
# subdirectories contain auxiliary inputs for various tests in their parent
# directories.
config.excludes = ["Inputs", "CMakeLists.txt", "README.txt", "LICENSE.txt"]

# Cap each test so a GPU hang fails one test instead of getting the suite
# stuck. Requires psutil; --timeout=N still overrides.
if lit_config.maxIndividualTestTime == 0:
    lit_config.maxIndividualTestTime = 300

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(
    config.offloadtest_obj_root, "test", config.offloadtest_suite
)

# Tweak the PATH to include the tools dir.
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

tool_dirs = [config.llvm_tools_dir, config.offloadtest_tools_dir]


llvm_config.with_system_environment(
    [
        "VK_ICD_FILENAMES",
        "VK_DRIVER_FILES",
        "VK_ADD_DRIVER_FILES",
        "VK_LAYER_PATH",
        "VK_ADD_LAYER_PATH",
        "VK_INSTANCE_LAYERS",
        "VK_LOADER_DRIVERS_SELECT",
        "VK_LOADER_DEBUG",
    ]
)

# Environment equivalents (useful for ninja):
#   OFFLOADTEST_GPU_NAME
GPUName = os.environ.get("OFFLOADTEST_GPU_NAME", "")
ShouldSearchByGPUName = len(GPUName) > 0

tools = [
    ToolSubst("FileCheck", FindTool("FileCheck")),
    ToolSubst("split-file", FindTool("split-file")),
    ToolSubst("imgdiff", FindTool("imgdiff")),
]


def getHighestShaderModel(features):
    if features == None:
        return 6, 0
    sm = features.get("HighestShaderModel", 6.0)
    major, minor = str(sm).split(".")
    return int(major), int(minor)


def setWaveSizeFeaturesDirectX(config, device):
    MinSize = device["Features"]["WaveLaneCountMin"]
    MaxSize = device["Features"]["WaveLaneCountMax"]
    if not MinSize or not MaxSize:
        return

    MinSizeInt = int(MinSize)
    MaxSizeInt = int(MaxSize)

    Wave_Prefix = "WaveSize_"

    while MinSizeInt <= MaxSizeInt:
        config.available_features.add(Wave_Prefix + str(MinSizeInt))
        MinSizeInt *= 2


def hostSupportsAVX512():
    # Check if the host CPU supports AVX-512 instructions.
    system = platform.system()
    if system == "Windows":
        import ctypes

        # PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(41))
    elif system == "Linux":
        # Applicable if run on WSL
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("flags"):
                        return "avx512f" in line.split()
        except (IOError, OSError):
            return False
        return False
    # Extend to relevant platforms when applicable
    return False


def setDeviceFeatures(config, device, compiler):
    API = device["API"]
    config.available_features.add(API)
    config.available_features.add(compiler)
    config.available_features.add(config.offloadtest_os)
    # Note: For now just Darwin. In the future just check
    # not Windows.
    if device["Driver"] and "Darwin" == config.offloadtest_os:
        config.available_features.add(device["Driver"])
    if "Microsoft Basic Render Driver" in device["Description"]:
        config.available_features.add("WARP")
        config.available_features.add(config.warp_arch)

    if "Intel" in device["Description"]:
        if device["GPUGeneration"] == "Intel Gen11-14/Xe":
            config.available_features.add("Intel-Gen-Current")
        if device["GPUGeneration"] == "Intel Gen7-10":
            config.available_features.add("Intel-Gen-10")
        config.available_features.add("Intel")
        if "UHD Graphics" in device["Description"] and API == "DirectX":
            # When Intel resolves the driver issue and tests XFAILing on the
            # feature below are resolved we can resolve
            # https://github.com/llvm/offload-test-suite/issues/226 by updating
            # this check to only XFAIL on old driver versions.
            config.available_features.add("Intel-Memory-Coherence-Issue-226")
    if "NVIDIA" in device["Description"]:
        config.available_features.add("NV")
    if "AMD" in device["Description"] or "Radeon" in device["Description"]:
        config.available_features.add("AMD")
    if "Qualcomm" in device["Description"]:
        config.available_features.add("QC")

    appleSilicon = re.search(r"\bApple M(\d+)\b", device["Description"])
    if appleSilicon:
        gen = appleSilicon.group(1)
        config.available_features.add(f"AppleM{gen}")

    if hostSupportsAVX512():
        config.available_features.add("AVX512")

    HighestShaderModel = getHighestShaderModel(device["Features"])
    sm_major, sm_minor = HighestShaderModel

    # Highest SM 6.x version DXC recognizes; used as the upper bound for
    # back-ends that don't report a D3D HighestShaderModel cap.
    HIGHEST_KNOWN_SM6_MINOR = 9

    # Expose SM_6_X features so tests can gate on a minimum SM
    # (e.g. `# REQUIRES: SM_6_6`).
    if device["API"] == "DirectX":
        # D3D12's HighestShaderModel cap is the top of a contiguous range
        # starting at SM 6.0 for any DXIL-capable device.
        if sm_major == 6:
            for minor in range(sm_minor + 1):
                config.available_features.add(f"SM_6_{minor}")
    else:
        # Vulkan/Metal device caps don't expose a D3D shader model; tests
        # that hit unimplemented intrinsics on those back-ends should XFAIL
        # the specific configuration.
        for minor in range(HIGHEST_KNOWN_SM6_MINOR + 1):
            config.available_features.add(f"SM_6_{minor}")

    if (6, 6) <= HighestShaderModel:
        # https://github.com/microsoft/DirectX-Specs/blob/master/d3d/HLSL_ShaderModel6_6.md#derivatives
        config.available_features.add("DerivativesInCompute")
        config.available_features.add("ComputeDerivativeGroupQuads")

    if (6, 7) <= HighestShaderModel:
        config.available_features.add("NativeQuadAll")
        config.available_features.add("NativeQuadAny")

    if device["API"] == "DirectX":
        if device["Features"].get("WaveOps", False):
            if (6, 5) <= HighestShaderModel:
                config.available_features.add("WaveMultiPrefix")
            if (6, 6) <= HighestShaderModel:
                config.available_features.add("WaveSizeSelection")
        if device["Features"].get("ResourceBindingTier", 0) >= 3:
            config.available_features.add("ResourceBindingTier3")
        # Tier 2 adds the shader instructions that take an LOD clamp.
        if device["Features"].get("TiledResourcesTier", 0) >= 2:
            config.available_features.add("LodClamp")
        if device["Features"].get("Native16BitShaderOpsSupported", False):
            config.available_features.add("Int16")
            config.available_features.add("Half")
        if device["Features"].get("DoublePrecisionFloatShaderOps", False):
            config.available_features.add("Double")
        if device["Features"].get("Int64ShaderOps", False):
            config.available_features.add("Int64")
        if device["Features"].get("AtomicInt64OnGroupSharedSupported", False):
            config.available_features.add("Int64GroupSharedAtomics")
        if device["Features"].get("AtomicInt64OnTypedResourceSupported", False):
            config.available_features.add("Int64TypedResourceAtomics")
        config.available_features.add("SampleRateShading")
        # D3D12 stores 64-bit texels as R32G32, which every device supports.
        config.available_features.add("Int64TypedResources")
        config.available_features.add("Int64SampledTextures")
        # Float32 atomic exchange on groupshared memory is core DXIL from
        # SM 6.0 on D3D12, with no separate capability bit to query.
        config.available_features.add("Float32GroupSharedAtomics")
        if device["Features"].get("MeshShaderTier", "NotSupported") != "NotSupported":
            config.available_features.add("MeshShader")
        if device["Features"].get("BarycentricsSupported", False):
            config.available_features.add("Barycentrics")
        if device["Features"].get("PSSpecifiedStencilRefSupported", False):
            config.available_features.add("ShaderStencilRef")
        if (
            device["Features"].get("VariableShadingRateTier", "NotSupported")
            != "NotSupported"
        ):
            config.available_features.add("FragmentShadingRate")
        setWaveSizeFeaturesDirectX(config, device)
        VPAndRTArrayIndexCap = (
            "VPAndRTArrayIndexFromAnyShaderFeedingRasterizer"
            "SupportedWithoutGSEmulation"
        )
        if device["Features"].get(VPAndRTArrayIndexCap, False):
            config.available_features.add("multi-viewport")
        if device["Features"].get("RaytracingTier", "NotSupported") != "NotSupported":
            config.available_features.add("acceleration-structure")
            # PSO-based raytracing (state objects, DispatchRays, SBT) needs
            # the same Tier1.0+ surface as inline RT on D3D12. The DX
            # backend implementation lands in a follow-up PR; until then
            # tests that REQUIRE this feature will still see the per-
            # backend not-yet-supported error and XFAIL where applicable.
            config.available_features.add("raytracing-pipeline")

    if device["API"] == "Metal":
        config.available_features.add("WaveMultiPrefix")
        config.available_features.add("Int16")
        config.available_features.add("Int64")
        config.available_features.add("Half")
        # Metal stores 64-bit texels as RG32Uint, which every device supports.
        config.available_features.add("Int64TypedResources")
        config.available_features.add("Int64SampledTextures")
        config.available_features.add("multi-viewport")
        config.available_features.add("SampleRateShading")
        if device["Features"].get("MeshShader", False):
            config.available_features.add("MeshShader")
        if device["Features"].get("supportsRaytracing", False):
            config.available_features.add("acceleration-structure")
            # The Metal RT pipeline path lowers DXIL → Metal IR via
            # metal_irconverter; gate on the same Raytracing-tier capability
            # as inline RT, matching the DX / VK plumbing-vs-impl split.
            config.available_features.add("raytracing-pipeline")

    if device["API"] == "Vulkan":
        if device["Features"].get("computeDerivativeGroupQuads", False):
            config.available_features.add("ComputeDerivativeGroupQuads")
            if device["Features"].get("shaderQuadControl", False) and device[
                "Features"
            ].get("shaderMaximalReconvergence", False):
                config.available_features.add("NativeQuadAll")
                config.available_features.add("NativeQuadAny")
        if device["Features"].get("shaderInt16", False):
            config.available_features.add("Int16")
        if device["Features"].get("shaderFloat16", False):
            config.available_features.add("Half")
        if device["Features"].get("shaderFloat64", False):
            config.available_features.add("Double")
        if device["Features"].get("shaderInt64", False):
            config.available_features.add("Int64")
        if device["Features"].get("storageInputOutput16", False):
            config.available_features.add("VulkanStorageInputOutput16")
        if device["Features"].get("sampleRateShading", False):
            config.available_features.add("SampleRateShading")
        if device["Features"].get("shaderSharedInt64Atomics", False):
            config.available_features.add("Int64GroupSharedAtomics")
        if device["Features"].get("shaderBufferInt64Atomics", False):
            config.available_features.add("VulkanInt64BufferAtomics")
        if device["Features"].get("shaderImageInt64Atomics", False):
            config.available_features.add("Int64TypedResourceAtomics")
            # `Int64TypedResources` requires the `Int64ImageEXT` SPIR-V
            # capability which is enabled by the `shaderImageInt64Atomics`
            # Vulkan feature. See:
            # https://github.khronos.org/Vulkan-Site/spec/latest/appendices/spirvenv.html
            config.available_features.add("Int64TypedResources")
        HasR64UintSampledImage = device["Features"].get("R64UintSampledImage", False)
        HasR64SintSampledImage = device["Features"].get("R64SintSampledImage", False)
        if HasR64UintSampledImage and HasR64SintSampledImage:
            config.available_features.add("Int64SampledTextures")
        if device["Features"].get("shaderSharedFloat32Atomics", False):
            config.available_features.add("Float32GroupSharedAtomics")
        if device["Features"].get("shaderBufferFloat32Atomics", False):
            config.available_features.add("VulkanFloat32BufferAtomics")
        if device["Features"].get("fragmentShaderBarycentric", False):
            config.available_features.add("Barycentrics")
        if device["Features"].get("pipelineFragmentShadingRate", False):
            config.available_features.add("FragmentShadingRate")
        if device["Features"].get("shaderResourceMinLod", False):
            config.available_features.add("LodClamp")
        if device["Features"].get("runtimeDescriptorArray", False):
            config.available_features.add("VulkanRuntimeDescriptorArray")
        if device["Features"].get("descriptorBindingPartiallyBound", False):
            config.available_features.add("VulkanDescriptorBindingPartiallyBound")
        HasMultiViewport = device["Features"].get("multiViewport", False)
        HasOutputViewportIndex = device["Features"].get(
            "shaderOutputViewportIndex", False
        )
        if HasMultiViewport and HasOutputViewportIndex:
            config.available_features.add("multi-viewport")

        # Add supported extensions.
        for Extension in device["Extensions"]:
            config.available_features.add(Extension["ExtensionName"])
            if Extension["ExtensionName"] == "VK_NV_shader_subgroup_partitioned":
                config.available_features.add("WaveMultiPrefix")
            if Extension["ExtensionName"] == "VK_EXT_mesh_shader":
                config.available_features.add("MeshShader")
            if Extension["ExtensionName"] == "VK_EXT_mutable_descriptor_type":
                config.available_features.add("VulkanMutableDescriptorType")
            if Extension["ExtensionName"] == "VK_EXT_shader_stencil_export":
                config.available_features.add("ShaderStencilRef")

        if "VK_KHR_acceleration_structure" in config.available_features:
            config.available_features.add("acceleration-structure")

        # Same plumbing-vs-impl split as DX: the lit detection tracks the
        # device capability, the backend implementation lands later. The
        # framework's RT bring-up returns a not-yet-supported error from
        # the Vulkan backend until PR 2 wires up VK_KHR_ray_tracing_pipeline.
        if "VK_KHR_ray_tracing_pipeline" in config.available_features:
            config.available_features.add("raytracing-pipeline")


profile_command = os.path.join(
    config.offloadtest_src_root, "utils", "profile_command.py"
)


# Using the profiling launcher allows capturing the commands commandline and
# generating unique filenames for the traces to avoid a single test overwriting
# the trace outputs.
def profiling_launcher(kind):
    if not config.offloadtest_enable_profiling:
        return None
    mode = config.offloadtest_profiling_mode
    if mode != "all" and mode != ("compile-time" if kind == "compile" else "runtime"):
        return None
    config.available_features.add("profiling-" + kind)
    return (
        f'"{sys.executable}" "{profile_command}" '
        f'--kind={kind} --output-dir="%t.profiles" --'
    )


compiler_launcher = profiling_launcher("compile")
offloader_launcher = profiling_launcher("runtime")

offloader_args = []
if config.offloadtest_test_warp:
    offloader_args.append("-warp")
if config.offloadtest_enable_debug:
    offloader_args.append("-debug-layer")
if config.offloadtest_enable_validation:
    offloader_args.append("-validation-layer")
# Pipelines are compiled from scratch each time, so profiles don't depend on
# what ran before.
if offloader_launcher:
    offloader_args.append("-disable-pipeline-cache")
if config.offloadtest_shader_analyzer:
    offloader_args.append(f'-shader-analyzer="{config.offloadtest_shader_analyzer}"')
    config.available_features.add("shader-analyzer")
if ShouldSearchByGPUName:
    offloader_args.extend([f'-adapter-regex="{GPUName}"'])
tools.append(
    ToolSubst(
        "%offloader",
        command=FindTool("offloader"),
        extra_args=offloader_args,
        launcher=offloader_launcher,
    )
)
tools.append(ToolSubst("%api_query", command=FindTool("api-query")))

config.substitutions.append(("%python", '"%s"' % (sys.executable)))
generate_test_groups_path = os.path.join(
    config.offloadtest_src_root, "utils", "generate_test_groups.py"
)
# LLVM's launcher adds lit to sys.path
lit_path = os.path.dirname(os.path.dirname(lit.__file__))
tools.append(
    ToolSubst(
        "%generate_test_groups",
        f'env PYTHONPATH="{lit_path}" "{sys.executable}" "{generate_test_groups_path}"',
    )
)

ExtraCompilerArgs = []
if config.offloadtest_enable_vulkan:
    ExtraCompilerArgs = ["-spirv", "-fspv-target-env=vulkan1.3"]
    if config.offloadtest_test_clang:
        ExtraCompilerArgs.append("-fspv-extension=DXC")
if config.offloadtest_enable_metal:
    # metal-irconverter version: 3.0.0
    MSCVersionOutput = subprocess.check_output(
        ["metal-shaderconverter", "--version"]
    ).decode("UTF-8")
    VersionRegex = re.compile(
        r"metal-irconverter version: ([0-9]+)\.([0-9]+)\.([0-9]+)")
    VersionMatch = VersionRegex.match(MSCVersionOutput)
    if VersionMatch:
        FullVersion = ".".join(VersionMatch.groups()[0:3])
        config.available_features.add("metal-shaderconverter-%s" % FullVersion)
        MajorVersion = int(VersionMatch.group(1))
        for I in range(1, MajorVersion + 1):
            config.available_features.add(
                f"metal-shaderconverter-{I}.0.0-or-later")

HLSLCompiler = ""
if config.offloadtest_test_clang:
    if os.path.exists(config.offloadtest_dxc_dir):
        ExtraCompilerArgs.append("--dxv-path=%s" % config.offloadtest_dxc_dir)
        tools.append(
            ToolSubst(
                "%dxc_target",
                FindTool("clang-dxc"),
                extra_args=ExtraCompilerArgs,
                launcher=compiler_launcher,
            )
        )
        tools.append(
            ToolSubst(
                "%dxc_target_lib",
                FindTool("clang-dxc"),
                extra_args=ExtraCompilerArgs,
                launcher=compiler_launcher,
            )
        )
    else:
        tools.append(
            ToolSubst(
                "%dxc_target",
                FindTool("clang-dxc"),
                extra_args=ExtraCompilerArgs,
                launcher=compiler_launcher,
            )
        )
        tools.append(
            ToolSubst(
                "%dxc_target_lib",
                FindTool("clang-dxc"),
                extra_args=ExtraCompilerArgs,
                launcher=compiler_launcher,
            )
        )
    HLSLCompiler = "Clang"
else:
    tools.append(
        ToolSubst(
            "%dxc_target",
            config.offloadtest_dxc,
            extra_args=ExtraCompilerArgs,
            launcher=compiler_launcher,
        )
    )
    # %dxc_target_lib is the DXIL-library variant: tests pass `-T lib_6_5`
    # (or similar) to emit a library with multiple entry points, which is
    # the input shape for RT pipeline state object creation. The compiler
    # binary is the same; the separate substitution names the intent so
    # the test reader can tell at a glance.
    tools.append(
        ToolSubst(
            "%dxc_target_lib",
            config.offloadtest_dxc,
            extra_args=ExtraCompilerArgs,
            launcher=compiler_launcher,
        )
    )
    HLSLCompiler = "DXC"

config.available_features.add(HLSLCompiler)

tools.append(ToolSubst("obj2yaml", FindTool("obj2yaml")))

llvm_config.add_tool_substitutions(tools, tool_dirs)

api_query = os.path.join(config.offloadtest_tools_dir, "api-query")
query_string = subprocess.check_output(api_query)
devices = yaml.safe_load(query_string)
target_device = None
# Find the right device to configure against
pattern = re.compile(GPUName, re.IGNORECASE)
for device in devices.get("Devices", []):
    is_warp = "Microsoft Basic Render Driver" in device["Description"]
    is_gpu_name_match = bool(pattern.search(device["Description"]))
    if device["API"] == "DirectX" and config.offloadtest_enable_d3d12:
        if ShouldSearchByGPUName and is_gpu_name_match:
            target_device = device
        elif is_warp and config.offloadtest_test_warp:
            target_device = device
        elif (
            not ShouldSearchByGPUName
            and not is_warp
            and not config.offloadtest_test_warp
        ):
            target_device = device
    if device["API"] == "Metal" and config.offloadtest_enable_metal:
        target_device = device
    if device["API"] == "Vulkan" and config.offloadtest_enable_vulkan:
        if ShouldSearchByGPUName and is_gpu_name_match:
            target_device = device
        elif not ShouldSearchByGPUName:
            target_device = device
    # Bail from the loop if we found a device that matches what we're looking for.
    if target_device:
        break

if not target_device:
    search_desc = (
        "matching regex '{}'".format(GPUName)
        if ShouldSearchByGPUName
        else "first compatible device"
    )
    reported = (
        ", ".join(d.get("Description", "<unknown>") for d in devices.get("Devices", []))
        or "<none>"
    )
    lit_config.fatal(
        "No target device found! Searched {}. "
        "Devices reported by api-query: {}".format(search_desc, reported)
    )
setDeviceFeatures(config, target_device, HLSLCompiler)

if "llvmpipe" in target_device.get("Description", "").lower():
    config.available_features.add("Lavapipe")

# Expose the host CPU architecture so tests can gate on it (e.g. XFAIL a test
# only when running on an ARM host).
host_machine = platform.machine().lower()
if host_machine in ("arm64", "aarch64"):
    config.available_features.add("host-arm64")
elif host_machine in ("x86_64", "amd64", "x64"):
    config.available_features.add("host-x86_64")
elif host_machine in ("x86", "i386", "i486", "i586", "i686"):
    config.available_features.add("host-x86")

if os.path.exists(config.goldenimage_dir):
    config.substitutions.append(("%goldenimage_dir", config.goldenimage_dir))
    config.available_features.add("goldenimage")
