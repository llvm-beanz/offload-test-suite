//===- gpu-exec.cpp - HLSL GPU Execution Tool -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//
//===----------------------------------------------------------------------===//

#include "API/API.h"
#include "API/Device.h"
#include "Config.h"
#include "Image/Image.h"
#include "Support/Check.h"
#include "Support/Pipeline.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/ToolOutputFile.h"
#include <string>

using namespace llvm;
using namespace offloadtest;

static cl::opt<std::string>
    InputPipeline(cl::Positional, cl::desc("<input pipeline description>"),
                  cl::value_desc("filename"));

static cl::list<std::string> InputShader(cl::Positional,
                                         cl::desc("<input compiled shader>"),
                                         cl::value_desc("filename"));

static cl::opt<GPUAPI>
    APIToUse("api", cl::desc("GPU API to use"), cl::init(GPUAPI::Unknown),
             cl::values(clEnumValN(GPUAPI::DirectX, "dx", "DirectX"),
                        clEnumValN(GPUAPI::Vulkan, "vk", "Vulkan"),
                        clEnumValN(GPUAPI::Metal, "mtl", "Metal")));

static cl::opt<std::string> OutputFilename("o", cl::desc("Output filename"),
                                           cl::value_desc("filename"),
                                           cl::init("-"));

static cl::opt<std::string>
    ImageOutput("r", cl::desc("Resource name to output as png"),
                cl::value_desc("<name>"), cl::init(""));

static cl::opt<bool>
    Quiet("quiet", cl::desc("Suppress printing the pipeline as output"));

static cl::opt<bool> Debug("debug-layer",
                           cl::desc("Enable runtime debug layers"));

static cl::opt<bool> Validation("validation-layer",
                                cl::desc("Enable runtime validation layers"));

static cl::opt<bool> UseWarp("warp", cl::desc("Use warp"));

static cl::opt<bool> DisablePipelineCache(
    "disable-pipeline-cache",
    cl::desc("Turn off the shader caches that make creating the same pipeline "
             "faster the next time (DirectX only; needs Developer Mode)"));

static cl::opt<std::string> AdapterRegex(
    "adapter-regex",
    cl::desc(
        "Case-insensitive regular expression to match GPU adapter description"),
    cl::value_desc("<regex>"), cl::init(""));

static cl::opt<std::string>
    TimeTrace("time-trace",
              cl::desc("Write a time trace to the specified file"),
              cl::value_desc("filename"));

static cl::opt<std::string> GPUTimingsFile(
    "gpu-timings",
    cl::desc("Measure GPU time with timestamp queries and write it as JSON to "
             "the specified file (kept out of the -time-trace output)"),
    cl::value_desc("filename"));

static cl::opt<std::string> ShaderAnalyzer(
    "shader-analyzer",
    cl::desc("Analyze each shader binary and write <input>.stats.json"),
    cl::value_desc("executable"), cl::ZeroOrMore);

static Expected<std::unique_ptr<MemoryBuffer>>
readFile(const std::string &Path) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> FileOrErr =
      MemoryBuffer::getFileOrSTDIN(Path);
  if (std::error_code EC = FileOrErr.getError())
    return createFileError(Path, EC);

  return std::move(FileOrErr.get());
}

static Error run();

// The spans are named after the GPUTimestamp points that bound them: Setup
// (uploads and acceleration-structure builds), Execute (the dispatch, draw or
// ray dispatch), Readback (copies back to the host) and Total. A backend that
// can only time the whole submission reports just Total.
static Error writeGPUTimings(const Device &D) {
  std::error_code EC;
  raw_fd_ostream OS(GPUTimingsFile, EC, sys::fs::OF_Text);
  if (EC)
    return createFileError(GPUTimingsFile, EC);
  const std::optional<GPUTimings> &T = D.getGPUTimings();
  json::OStream J(OS, 2);
  J.object([&] {
    J.attribute("version", 1);
    J.attribute("api", D.getAPIName());
    J.attribute("device", D.getDescription());
    J.attribute("driver_version", D.getDriverVersion());
    J.attribute("pipeline", InputPipeline);
    J.attribute("supported", T.has_value());
    if (T && T->Frequency > 0)
      J.attribute("timestamp_frequency_hz", T->Frequency);
    J.attributeObject("spans_us", [&] {
      if (T)
        for (const auto &[Name, Us] : T->SpansUs)
          J.attribute(Name, Us);
    });
  });
  OS << "\n";
  if (!T)
    errs() << "warning: " << D.getAPIName()
           << " did not report GPU timings for this device.\n";
  return Error::success();
}

int main(int ArgC, char **ArgV) {
  const InitLLVM X(ArgC, ArgV);
  cl::ParseCommandLineOptions(ArgC, ArgV, "GPU Execution Tool");

  if (!TimeTrace.empty())
    timeTraceProfilerInitialize(500, ArgV[0]);

  Error RunErr = [] {
    const TimeTraceScope Scope("Offloader", InputPipeline);
    return run();
  }();

  int Status = 0;
  if (RunErr) {
    logAllUnhandledErrors(std::move(RunErr), errs(), "gpu-exec: error: ");
    Status = 1;
  }
  if (!TimeTrace.empty()) {
    if (Error Err = timeTraceProfilerWrite(TimeTrace, "")) {
      logAllUnhandledErrors(std::move(Err), errs(), "gpu-exec: error: ");
      Status = 1;
    }
    timeTraceProfilerCleanup();
  }
  return Status;
}

static bool matchesRegexIgnoreCase(StringRef GPUDescription,
                                   StringRef SearchExpr) {
  const llvm::Regex R(SearchExpr, llvm::Regex::IgnoreCase);
  return R.isValid() && R.match(GPUDescription);
}

static Error run() {
  const DeviceConfig Config = {Debug, Validation, DisablePipelineCache};
  auto DevicesOrErr = initializeDevices(Config);
  if (!DevicesOrErr)
    return DevicesOrErr.takeError();
  auto Devices = std::move(*DevicesOrErr);

  std::unique_ptr<MemoryBuffer> PipelineBuf;
  Pipeline PipelineDesc;
  {
    const TimeTraceScope Scope("LoadPipeline", InputPipeline);
    auto BufferOrErr = readFile(InputPipeline);
    if (!BufferOrErr)
      return BufferOrErr.takeError();
    PipelineBuf = std::move(*BufferOrErr);
    yaml::Input YIn(PipelineBuf->getBuffer());
    YIn >> PipelineDesc;
    if (std::error_code EC = YIn.error())
      return errorCodeToError(EC);
  }

  {
    const TimeTraceScope Scope("LoadShaders");
    // Read in the shaders.
    //
    // RayTracing pipelines compile every entry point — raygen, miss,
    // closest-hit, any-hit, intersection, callable — into a single DXIL
    // library via `dxc -T lib_6_x` / `clang-dxc -T lib_6_x`. That's the
    // shape every real DXR app ships: D3D12's CreateStateObject requires a
    // DXIL-library subobject anyway, and the driver fuses entry points
    // across the whole library at link time. So when an RT pipeline is
    // paired with a single input file, fan that one blob across every
    // Shaders[] entry rather than asking the test author to duplicate the
    // path N times on the offloader command line.
    if (PipelineDesc.isRayTracing() && InputShader.size() == 1 &&
        PipelineDesc.Shaders.size() > 1) {
      auto Lib = readFile(InputShader[0]);
      if (!Lib)
        return Lib.takeError();
      const StringRef LibBytes = (*Lib)->getBuffer();
      const StringRef LibName = (*Lib)->getBufferIdentifier();
      for (size_t I = 0; I < PipelineDesc.Shaders.size(); ++I)
        PipelineDesc.Shaders[I].Shader =
            MemoryBuffer::getMemBufferCopy(LibBytes, LibName);
    } else {
      if (InputShader.size() != PipelineDesc.Shaders.size())
        return createStringError(
            std::errc::invalid_argument,
            "Pipeline description expects %d shader(s) %d provided",
            PipelineDesc.Shaders.size(), InputShader.size());

      for (size_t I = 0; I < InputShader.size(); ++I) {
        auto Shader = readFile(InputShader[I]);
        if (!Shader)
          return Shader.takeError();
        PipelineDesc.Shaders[I].Shader = std::move(*Shader);
      }
    }
  }

  if (!ShaderAnalyzer.empty()) {
    auto Analyzer = sys::findProgramByName(ShaderAnalyzer.getValue());
    if (!Analyzer)
      return createFileError(ShaderAnalyzer.getValue(), Analyzer.getError());

    for (const auto &Shader : InputShader) {
      const TimeTraceScope Scope("AnalyzeShader", Shader);
      const std::string Stats = Shader + ".stats.json";
      const StringRef Args[] = {*Analyzer, Shader, "-o", Stats};
      std::string Message;
      int Status = sys::ExecuteAndWait(*Analyzer, Args, std::nullopt, {}, 0, 0,
                                       &Message);
      if (Status != 0) {
        if (Message.empty())
          Message = "exit code " + std::to_string(Status);
        return createStringError("Shader analyzer '%s' failed for '%s': %s",
                                 Analyzer->c_str(), Shader.c_str(),
                                 Message.c_str());
      }
    }
  }

  // Try to guess the API by reading the shader binary.
  const StringRef Binary = PipelineDesc.Shaders[0].Shader->getBuffer();
  if (APIToUse == GPUAPI::Unknown) {
    if (Binary.starts_with("DXBC")) {
#ifdef __APPLE__
      APIToUse = GPUAPI::Metal;
      outs() << "Using Metal API\n";
#else
      APIToUse = GPUAPI::DirectX;
      outs() << "Using DirectX API\n";
#endif
    } else if (*reinterpret_cast<const uint32_t *>(Binary.data()) ==
               0x07230203) {
      APIToUse = GPUAPI::Vulkan;
      outs() << "Using Vulkan API\n";
    }
  }

  if (UseWarp && APIToUse != GPUAPI::DirectX)
    return createStringError(std::errc::executable_format_error,
                             "WARP required DirectX API");

  if (APIToUse == GPUAPI::Unknown)
    return createStringError(
        std::errc::executable_format_error,
        "Could not identify API to execute provided shader");

  for (const auto &D : Devices) {
    if (D->getAPI() != APIToUse)
      continue;
    if (UseWarp && D->getDescription() != "Microsoft Basic Render Driver")
      continue;
    if (!AdapterRegex.empty() &&
        !matchesRegexIgnoreCase(D->getDescription(), AdapterRegex))
      continue;
    D->setCollectGPUTimings(!GPUTimingsFile.empty());
    {
      const TimeTraceScope Scope("ExecuteProgram", [&] {
        return (D->getAPIName() + ": " + D->getDescription()).str();
      });
      if (Error Err = D->executeProgram(PipelineDesc))
        return Err;
    }
    if (!GPUTimingsFile.empty())
      if (Error Err = writeGPUTimings(*D))
        return Err;

    // check the results
    {
      const TimeTraceScope Scope("VerifyResults");
      llvm::Error ResultErr = Error::success();
      for (const auto &R : PipelineDesc.Results)
        ResultErr = llvm::joinErrors(std::move(ResultErr), verifyResult(R));
      if (ResultErr)
        return ResultErr;
    }

    for (const auto &B : PipelineDesc.Buffers) {
      if (B.Name == ImageOutput) {
        if (B.ArraySize != 1)
          return createStringError(std::errc::invalid_argument,
                                   "Cannot output image for buffer '%s' with "
                                   "array size %d, which is greater than 1",
                                   B.Name.c_str(), B.ArraySize);

        const TimeTraceScope Scope("WriteOutput", OutputFilename);
        const ImageRef Img = ImageRef(B);
        return Image::writePNG(Img, OutputFilename);
      }
    }

    if (Quiet)
      return Error::success();

    llvm::sys::fs::OpenFlags OpenFlags = llvm::sys::fs::OF_None;
    if (ImageOutput.empty()) {
      const TimeTraceScope Scope("WriteOutput", OutputFilename);
      std::error_code EC;
      OpenFlags |= llvm::sys::fs::OF_Text;
      auto Out =
          std::make_unique<llvm::ToolOutputFile>(OutputFilename, EC, OpenFlags);
      if (EC)
        return errorCodeToError(EC);

      yaml::Output YOut(Out->os());
      YOut << PipelineDesc;
      Out->keep();
      return Error::success();
    }

    return createStringError(Twine("No descriptor with name ") + ImageOutput);
  }
  return createStringError("No matching device available.");
}
