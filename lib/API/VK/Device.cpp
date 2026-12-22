//===- VX/Device.cpp - Vulkan Device API ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//
//===----------------------------------------------------------------------===//

#include "API/Device.h"
#include "API/Encoder.h"
#include "API/FormatConversion.h"
#include "Support/Pipeline.h"
#include "Support/VkError.h"
#include "VKResources.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/TimeProfiler.h"

#include "../Util.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <system_error>

using namespace offloadtest;

#define VKFormats(FMT, BITS)                                                   \
  if (Channels == 1)                                                           \
    return VK_FORMAT_R##BITS##_##FMT;                                          \
  if (Channels == 2)                                                           \
    return VK_FORMAT_R##BITS##G##BITS##_##FMT;                                 \
  if (Channels == 3)                                                           \
    return VK_FORMAT_R##BITS##G##BITS##B##BITS##_##FMT;                        \
  if (Channels == 4)                                                           \
    return VK_FORMAT_R##BITS##G##BITS##B##BITS##A##BITS##_##FMT;

static VkFormat getVKFormat(DataFormat Format, int Channels) {
  switch (Format) {
  case DataFormat::Int16:
    VKFormats(SINT, 16) break;
  case DataFormat::UInt16:
    VKFormats(UINT, 16) break;
  case DataFormat::Int32:
    VKFormats(SINT, 32) break;
  case DataFormat::UInt32:
    VKFormats(UINT, 32) break;
  case DataFormat::Float32:
    VKFormats(SFLOAT, 32) break;
  case DataFormat::Int64:
    if (Channels == 2)
      return VK_FORMAT_R32G32B32A32_SINT;
    VKFormats(SINT, 64) break;
  case DataFormat::UInt64:
    if (Channels == 2)
      return VK_FORMAT_R32G32B32A32_UINT;
    VKFormats(UINT, 64) break;
  case DataFormat::Float64:
    VKFormats(SFLOAT, 64) break;
  case DataFormat::Depth32:
    if (Channels != 1)
      llvm_unreachable("Depth32 format only supports a single channel.");
    return VK_FORMAT_D32_SFLOAT;
  default:
    llvm_unreachable("Unsupported Resource format specified");
  }
  return VK_FORMAT_UNDEFINED;
}

static VkDescriptorType getDescriptorType(const ResourceKind RK) {
  switch (RK) {
  case ResourceKind::Buffer:
    return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  case ResourceKind::RWBuffer:
    return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;

  case ResourceKind::Texture1D:
  case ResourceKind::Texture1DArray:
  case ResourceKind::Texture2D:
  case ResourceKind::Texture2DArray:
  case ResourceKind::Texture3D:
  case ResourceKind::TextureCube:
  case ResourceKind::TextureCubeArray:
    return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;

  case ResourceKind::RWTexture1D:
  case ResourceKind::RWTexture1DArray:
  case ResourceKind::RWTexture2D:
  case ResourceKind::RWTexture2DArray:
  case ResourceKind::RWTexture3D:
    return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

  case ResourceKind::ByteAddressBuffer:
  case ResourceKind::RWByteAddressBuffer:
  case ResourceKind::StructuredBuffer:
  case ResourceKind::RWStructuredBuffer:
    return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;

  case ResourceKind::ConstantBuffer:
    return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

  case ResourceKind::Sampler:
    return VK_DESCRIPTOR_TYPE_SAMPLER;
  case ResourceKind::SampledTexture2D:
    return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  case ResourceKind::AccelerationStructure:
    return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  }
  llvm_unreachable("All cases handled");
}

namespace {

// DXC's SPIR-V backend lowers `ResourceDescriptorHeap` /
// `SamplerDescriptorHeap` accesses into unbounded runtime arrays living in
// descriptor set 0. Each heap takes a single binding, picked from the bindings
// left unused by the explicitly bound resources, in the order resource heap,
// sampler heap, then the counters belonging to the resource heap. If more than
// one resource type is read from the resource heap, DXC emits one runtime array
// per type, all aliasing that same binding, which Vulkan can only express with
// VK_DESCRIPTOR_TYPE_MUTABLE_EXT. See the
// "ResourceDescriptorHeaps & SamplerDescriptorHeaps" section of DXC's
// docs/SPIR-V.rst.
struct DescriptorHeapLayout {
  static constexpr uint32_t NoBinding = ~0U;
  uint32_t ResourceHeapBinding = NoBinding;
  uint32_t SamplerHeapBinding = NoBinding;
  uint32_t CounterHeapBinding = NoBinding;
  uint32_t ResourceHeapSize = 0;
  uint32_t SamplerHeapSize = 0;
  uint32_t CounterHeapSize = 0;
  llvm::SmallVector<VkDescriptorType, 4> ResourceHeapTypes;

  bool hasResourceHeap() const { return ResourceHeapBinding != NoBinding; }
  bool hasSamplerHeap() const { return SamplerHeapBinding != NoBinding; }
  bool hasCounterHeap() const { return CounterHeapBinding != NoBinding; }
  bool empty() const { return !hasResourceHeap() && !hasSamplerHeap(); }
  bool needsMutableDescriptorType() const {
    return ResourceHeapTypes.size() > 1;
  }
  VkDescriptorType getResourceHeapDescriptorType() const {
    assert(hasResourceHeap() && "No resource heap in this pipeline");
    return needsMutableDescriptorType() ? VK_DESCRIPTOR_TYPE_MUTABLE_EXT
                                        : ResourceHeapTypes[0];
  }
  void addResourceHeapType(ResourceKind RK) {
    const VkDescriptorType Type = getDescriptorType(RK);
    if (!llvm::is_contained(ResourceHeapTypes, Type))
      ResourceHeapTypes.push_back(Type);
  }
};

} // namespace

static DescriptorHeapLayout
computeDescriptorHeapLayout(const BindingsDesc &Bindings) {
  DescriptorHeapLayout Layout;
  llvm::SmallDenseSet<uint32_t, 8> UsedBindings;
  bool UsesSamplerHeap = false;
  bool UsesCounterHeap = false;

  for (size_t SetIdx = 0, SetCount = Bindings.DescriptorSetDescs.size();
       SetIdx < SetCount; ++SetIdx) {
    for (const ResourceBindingDesc &RB :
         Bindings.DescriptorSetDescs[SetIdx].ResourceBindings) {
      if (!RB.HeapIndex) {
        // The heaps are allocated out of the bindings left free in set 0.
        if (SetIdx == 0 && RB.VKBinding) {
          UsedBindings.insert(RB.VKBinding->Binding);
          if (RB.VKBinding->CounterBinding)
            UsedBindings.insert(*RB.VKBinding->CounterBinding);
        }
        continue;
      }
      const uint32_t End = *RB.HeapIndex + RB.DescriptorCount;
      if (RB.Kind == ResourceKind::Sampler) {
        UsesSamplerHeap = true;
        Layout.SamplerHeapSize = std::max(Layout.SamplerHeapSize, End);
      } else {
        Layout.ResourceHeapSize = std::max(Layout.ResourceHeapSize, End);
        Layout.addResourceHeapType(RB.Kind);
        // A counter shares the heap index of the resource it belongs to.
        if (RB.HasCounter) {
          UsesCounterHeap = true;
          Layout.CounterHeapSize = std::max(Layout.CounterHeapSize, End);
        }
      }
    }
  }

  uint32_t NextBinding = 0;
  auto TakeBinding = [&]() {
    while (UsedBindings.contains(NextBinding))
      ++NextBinding;
    return NextBinding++;
  };
  if (!Layout.ResourceHeapTypes.empty())
    Layout.ResourceHeapBinding = TakeBinding();
  if (UsesSamplerHeap)
    Layout.SamplerHeapBinding = TakeBinding();
  if (UsesCounterHeap)
    Layout.CounterHeapBinding = TakeBinding();
  return Layout;
}

static VkFilter getVKFilter(FilterMode Mode) {
  switch (Mode) {
  case FilterMode::Nearest:
    return VK_FILTER_NEAREST;
  case FilterMode::Linear:
    return VK_FILTER_LINEAR;
  }
  llvm_unreachable("All filter cases handled");
}

static VkSamplerAddressMode getVKAddressMode(AddressMode Mode) {
  switch (Mode) {
  case AddressMode::Clamp:
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  case AddressMode::Repeat:
    return VK_SAMPLER_ADDRESS_MODE_REPEAT;
  case AddressMode::Mirror:
    return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
  case AddressMode::Border:
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
  case AddressMode::MirrorOnce:
    return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
  }
  llvm_unreachable("All address mode cases handled");
}

static VkCompareOp getVKCompareOp(CompareFunction Func) {
  switch (Func) {
  case CompareFunction::Never:
    return VK_COMPARE_OP_NEVER;
  case CompareFunction::Less:
    return VK_COMPARE_OP_LESS;
  case CompareFunction::Equal:
    return VK_COMPARE_OP_EQUAL;
  case CompareFunction::LessEqual:
    return VK_COMPARE_OP_LESS_OR_EQUAL;
  case CompareFunction::Greater:
    return VK_COMPARE_OP_GREATER;
  case CompareFunction::NotEqual:
    return VK_COMPARE_OP_NOT_EQUAL;
  case CompareFunction::GreaterEqual:
    return VK_COMPARE_OP_GREATER_OR_EQUAL;
  case CompareFunction::Always:
    return VK_COMPARE_OP_ALWAYS;
  }
  llvm_unreachable("All compare op cases handled");
}

static VkPipelineDepthStencilStateCreateInfo
getVKDepthStencilState(const StencilState &Stencil) {
  VkPipelineDepthStencilStateCreateInfo Desc = {};
  Desc.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  Desc.depthTestEnable = VK_TRUE;
  Desc.depthWriteEnable = VK_TRUE;
  Desc.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
  Desc.stencilTestEnable = Stencil.Enabled;
  Desc.front.failOp = VK_STENCIL_OP_KEEP;
  Desc.front.passOp = VK_STENCIL_OP_KEEP;
  Desc.front.depthFailOp = VK_STENCIL_OP_KEEP;
  Desc.front.compareOp = getVKCompareOp(Stencil.ComparisonOp);
  Desc.front.compareMask = 0xff;
  Desc.front.writeMask = 0xff;
  Desc.back = Desc.front;
  return Desc;
}

static VkBufferUsageFlagBits getFlagBits(const ResourceKind RK) {
  switch (RK) {
  case ResourceKind::Buffer:
    return VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
  case ResourceKind::RWBuffer:
    return VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
  case ResourceKind::ByteAddressBuffer:
  case ResourceKind::RWByteAddressBuffer:
  case ResourceKind::StructuredBuffer:
  case ResourceKind::RWStructuredBuffer:
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  case ResourceKind::ConstantBuffer:
    return VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
  case ResourceKind::Texture1D:
  case ResourceKind::RWTexture1D:
  case ResourceKind::Texture1DArray:
  case ResourceKind::RWTexture1DArray:
  case ResourceKind::Texture2D:
  case ResourceKind::RWTexture2D:
  case ResourceKind::Texture2DArray:
  case ResourceKind::RWTexture2DArray:
  case ResourceKind::Texture3D:
  case ResourceKind::RWTexture3D:
  case ResourceKind::TextureCube:
  case ResourceKind::TextureCubeArray:
  case ResourceKind::Sampler:
  case ResourceKind::SampledTexture2D:
  case ResourceKind::AccelerationStructure:
    llvm_unreachable(
        "Textures, samplers, and AS don't have buffer usage bits!");
  }
  llvm_unreachable("All cases handled");
}

static VkImageViewType getImageViewType(const ResourceKind RK) {
  switch (RK) {
  case ResourceKind::Texture1D:
  case ResourceKind::RWTexture1D:
    return VK_IMAGE_VIEW_TYPE_1D;
  case ResourceKind::Texture1DArray:
  case ResourceKind::RWTexture1DArray:
    return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
  case ResourceKind::Texture2D:
  case ResourceKind::RWTexture2D:
  case ResourceKind::SampledTexture2D:
    return VK_IMAGE_VIEW_TYPE_2D;
  case ResourceKind::Texture2DArray:
  case ResourceKind::RWTexture2DArray:
    return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  case ResourceKind::Texture3D:
  case ResourceKind::RWTexture3D:
    return VK_IMAGE_VIEW_TYPE_3D;
  case ResourceKind::TextureCube:
    return VK_IMAGE_VIEW_TYPE_CUBE;
  case ResourceKind::TextureCubeArray:
    return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
  case ResourceKind::Buffer:
  case ResourceKind::RWBuffer:
  case ResourceKind::ByteAddressBuffer:
  case ResourceKind::RWByteAddressBuffer:
  case ResourceKind::StructuredBuffer:
  case ResourceKind::RWStructuredBuffer:
  case ResourceKind::ConstantBuffer:
  case ResourceKind::Sampler:
  case ResourceKind::AccelerationStructure:
    llvm_unreachable("Not an image view!");
  }
  llvm_unreachable("All cases handled");
}

static VkImageType getVKImageType(ResourceDimension Dim) {
  switch (Dim) {
  case ResourceDimension::Dim1D:
    return VK_IMAGE_TYPE_1D;
  case ResourceDimension::Dim2D:
  case ResourceDimension::Cube:
    // A cube map is a 2D image with six layers per cube.
    return VK_IMAGE_TYPE_2D;
  case ResourceDimension::Dim3D:
    return VK_IMAGE_TYPE_3D;
  }
  llvm_unreachable("All texture dimensions handled");
}

static VkImageType getVKImageType(const ResourceKind RK) {
  switch (RK) {
  case ResourceKind::Texture1D:
  case ResourceKind::RWTexture1D:
  case ResourceKind::Texture1DArray:
  case ResourceKind::RWTexture1DArray:
    return getVKImageType(ResourceDimension::Dim1D);
  case ResourceKind::Texture2D:
  case ResourceKind::RWTexture2D:
  case ResourceKind::SampledTexture2D:
  case ResourceKind::Texture2DArray:
  case ResourceKind::RWTexture2DArray:
    // Texture arrays are 2D images with more than one layer.
    return getVKImageType(ResourceDimension::Dim2D);
  case ResourceKind::Texture3D:
  case ResourceKind::RWTexture3D:
    return getVKImageType(ResourceDimension::Dim3D);
  case ResourceKind::TextureCube:
  case ResourceKind::TextureCubeArray:
    return getVKImageType(ResourceDimension::Cube);
  default:
    llvm_unreachable("Unsupported image kind");
  }
  llvm_unreachable("All cases handled");
}

static VkImageAspectFlags getVKAspectMask(const CPUBuffer &B) {
  return B.Format == DataFormat::Depth32 ? VK_IMAGE_ASPECT_DEPTH_BIT
                                         : VK_IMAGE_ASPECT_COLOR_BIT;
}

// The full subresource range (every mip of every array slice) of a pipeline
// texture resource.
static VkImageSubresourceRange getVKFullSubresourceRange(const CPUBuffer &B) {
  VkImageSubresourceRange SubRange = {};
  SubRange.aspectMask = getVKAspectMask(B);
  SubRange.baseMipLevel = 0;
  SubRange.levelCount = B.OutputProps.MipLevels;
  SubRange.baseArrayLayer = 0;
  SubRange.layerCount = B.OutputProps.ArraySlices;
  return SubRange;
}

// Build the buffer <-> image copy regions covering every (mip, slice)
// subresource of a texture. Vulkan staging buffers are tightly packed and
// ordered slice-major (the full mip chain of slice 0, then the mip chain of
// slice 1, and so on), matching `computeTightTextureUploadLayout` and D3D12's
// `Mip + Slice * MipLevels` subresource ordering, so the same data feeds both
// backends.
static llvm::SmallVector<VkBufferImageCopy>
getTextureCopyRegions(const TextureCreateDesc &Desc) {
  const VkImageAspectFlags AspectMask = isDepthFormat(Desc.Fmt)
                                            ? VK_IMAGE_ASPECT_DEPTH_BIT
                                            : VK_IMAGE_ASPECT_COLOR_BIT;
  const uint32_t ElementSize = getFormatSizeInBytes(Desc.Fmt);
  llvm::SmallVector<VkBufferImageCopy> Regions;
  Regions.reserve(Desc.getSubresourceCount());
  uint64_t CurrentOffset = 0;
  for (uint32_t Slice = 0; Slice < Desc.ArraySlices; ++Slice) {
    for (uint32_t Mip = 0; Mip < Desc.MipLevels; ++Mip) {
      const uint32_t MipWidth = Desc.getMipWidth(Mip);
      const uint32_t MipHeight = Desc.getMipHeight(Mip);
      VkBufferImageCopy Region = {};
      Region.bufferOffset = CurrentOffset;
      Region.imageSubresource.aspectMask = AspectMask;
      Region.imageSubresource.mipLevel = Mip;
      Region.imageSubresource.baseArrayLayer = Slice;
      Region.imageSubresource.layerCount = 1;
      Region.imageExtent = {MipWidth, MipHeight, 1};
      Regions.push_back(Region);
      CurrentOffset += uint64_t(MipWidth) * MipHeight * ElementSize;
    }
  }
  return Regions;
}

// As above, for a legacy pipeline texture resource.
static llvm::SmallVector<VkBufferImageCopy>
getTextureCopyRegions(const CPUBuffer &B) {
  const VkImageAspectFlags AspectMask = getVKAspectMask(B);
  llvm::SmallVector<VkBufferImageCopy> Regions;
  uint64_t CurrentOffset = 0;
  for (int Slice = 0; Slice < B.OutputProps.ArraySlices; ++Slice) {
    for (int Mip = 0; Mip < B.OutputProps.MipLevels; ++Mip) {
      VkBufferImageCopy Region = {};
      Region.bufferOffset = CurrentOffset;
      Region.imageSubresource.aspectMask = AspectMask;
      Region.imageSubresource.mipLevel = Mip;
      Region.imageSubresource.baseArrayLayer = Slice;
      Region.imageSubresource.layerCount = 1;
      Region.imageExtent.width =
          std::max(1u, static_cast<uint32_t>(B.OutputProps.Width) >> Mip);
      Region.imageExtent.height =
          std::max(1u, static_cast<uint32_t>(B.OutputProps.Height) >> Mip);
      Region.imageExtent.depth =
          std::max(1u, static_cast<uint32_t>(B.OutputProps.Depth) >> Mip);
      Regions.push_back(Region);
      CurrentOffset += static_cast<uint64_t>(Region.imageExtent.width) *
                       Region.imageExtent.height * Region.imageExtent.depth *
                       B.getElementSize();
    }
  }
  return Regions;
}

static VkShaderStageFlagBits getShaderStageFlag(Stages Stage) {
  switch (Stage) {
  case Stages::Compute:
    return VK_SHADER_STAGE_COMPUTE_BIT;
  case Stages::Vertex:
    return VK_SHADER_STAGE_VERTEX_BIT;
  case Stages::Hull:
    return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
  case Stages::Domain:
    return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
  case Stages::Geometry:
    return VK_SHADER_STAGE_GEOMETRY_BIT;
  case Stages::Pixel:
    return VK_SHADER_STAGE_FRAGMENT_BIT;
  case Stages::Amplification:
    return VK_SHADER_STAGE_TASK_BIT_EXT;
  case Stages::Mesh:
    return VK_SHADER_STAGE_MESH_BIT_EXT;
  case Stages::RayGeneration:
    return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
  case Stages::Miss:
    return VK_SHADER_STAGE_MISS_BIT_KHR;
  case Stages::ClosestHit:
    return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
  case Stages::AnyHit:
    return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
  case Stages::Intersection:
    return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
  case Stages::Callable:
    return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  }
  llvm_unreachable("All cases handled");
}

static VkPrimitiveTopology getVkPrimitiveTopology(PrimitiveTopology Topology) {
  switch (Topology) {
  case PrimitiveTopology::TriangleList:
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  case PrimitiveTopology::PointList:
    return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
  case PrimitiveTopology::PatchList:
    return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
  case PrimitiveTopology::LineList:
    return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
  }
  llvm_unreachable("All PrimitiveTopology cases handled");
}

static VkExtent2D getVkFragmentShadingRateExtent(FragmentShadingRate Rate) {
  switch (Rate) {
  case FragmentShadingRate::Rate1x1:
    return {1, 1};
  case FragmentShadingRate::Rate1x2:
    return {1, 2};
  case FragmentShadingRate::Rate2x1:
    return {2, 1};
  case FragmentShadingRate::Rate2x2:
    return {2, 2};
  case FragmentShadingRate::Rate2x4:
    return {2, 4};
  case FragmentShadingRate::Rate4x2:
    return {4, 2};
  case FragmentShadingRate::Rate4x4:
    return {4, 4};
  }
  llvm_unreachable("All FragmentShadingRate cases handled");
}

static std::string getMessageSeverityString(
    VkDebugUtilsMessageSeverityFlagBitsEXT MessageSeverity) {
  if (MessageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
    return "Error";
  if (MessageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
    return "Warning";
  if (MessageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT)
    return "Info";
  if (MessageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT)
    return "Verbose";
  return "Unknown";
}

static VkBool32
debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT MessageSeverity,
              VkDebugUtilsMessageTypeFlagsEXT MessageType,
              const VkDebugUtilsMessengerCallbackDataEXT *Data, void *) {
  // Only interested in messages from the validation layers.
  if (!(MessageType & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT))
    return VK_FALSE;

  llvm::dbgs() << "Validation " << getMessageSeverityString(MessageSeverity);
  llvm::dbgs() << ": [ " << Data->pMessageIdName << " ]\n";
  llvm::dbgs() << Data->pMessage;

  for (uint32_t I = 0; I < Data->objectCount; I++) {
    llvm::dbgs() << '\n';
    if (Data->pObjects[I].pObjectName) {
      llvm::dbgs() << "[" << Data->pObjects[I].pObjectName << "]";
    }
  }
  llvm::dbgs() << '\n';

  // Return true to turn the validation error or warning into an error in the
  // vulkan API. This should causes tests to fail.
  const bool IsErrorOrWarning =
      MessageSeverity & (VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT);
  if (IsErrorOrWarning)
    return VK_TRUE;

  // Continue to run even with VERBOSE and INFO messages.
  return VK_FALSE;
}

static VkDebugUtilsMessengerEXT registerDebugUtilCallback(VkInstance Instance) {
  VkDebugUtilsMessengerCreateInfoEXT CreateInfo = {};
  CreateInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  CreateInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  CreateInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  CreateInfo.pfnUserCallback = debugCallback;
  CreateInfo.pUserData = nullptr; // Optional
  auto Func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
      Instance, "vkCreateDebugUtilsMessengerEXT");
  if (Func == nullptr)
    return VK_NULL_HANDLE;

  VkDebugUtilsMessengerEXT DebugMessenger;
  Func(Instance, &CreateInfo, nullptr, &DebugMessenger);
  return DebugMessenger;
}

static llvm::Expected<uint32_t>
getMemoryIndex(VkPhysicalDevice Device, uint32_t MemoryTypeBits,
               VkMemoryPropertyFlags MemoryFlags) {
  VkPhysicalDeviceMemoryProperties MemProperties;
  vkGetPhysicalDeviceMemoryProperties(Device, &MemProperties);
  for (uint32_t I = 0; I < MemProperties.memoryTypeCount; ++I) {
    const uint32_t Bit = (1u << I);
    if ((MemoryTypeBits & Bit) == 0)
      continue;
    if ((MemProperties.memoryTypes[I].propertyFlags & MemoryFlags) ==
        MemoryFlags)
      return I;
  }
  return llvm::createStringError(std::errc::not_enough_memory,
                                 "Could not identify appropriate memory.");
}

static llvm::SmallVector<VkLayerProperties, 0> queryInstanceLayers() {
  uint32_t LayerCount;
  vkEnumerateInstanceLayerProperties(&LayerCount, nullptr);

  llvm::SmallVector<VkLayerProperties, 0> Layers;
  if (LayerCount == 0)
    return Layers;

  Layers.resize(LayerCount);
  vkEnumerateInstanceLayerProperties(&LayerCount, Layers.data());

  return Layers;
}

static bool
isLayerSupported(const llvm::SmallVector<VkLayerProperties, 0> &Layers,
                 llvm::StringRef QueryName) {
  for (auto &Layer : Layers) {
    if (Layer.layerName == QueryName)
      return true;
  }
  return false;
}

static llvm::SmallVector<VkExtensionProperties, 0>
queryInstanceExtensions(const char *InstanceLayer) {
  uint32_t ExtCount;
  vkEnumerateInstanceExtensionProperties(InstanceLayer, &ExtCount, nullptr);

  llvm::SmallVector<VkExtensionProperties, 0> Extensions;
  if (ExtCount == 0)
    return Extensions;

  Extensions.resize(ExtCount);
  vkEnumerateInstanceExtensionProperties(nullptr, &ExtCount, Extensions.data());

  return Extensions;
}

static llvm::SmallVector<VkExtensionProperties, 0>
queryDeviceExtensions(VkPhysicalDevice PhysicalDevice) {
  uint32_t ExtCount;
  vkEnumerateDeviceExtensionProperties(PhysicalDevice, nullptr, &ExtCount,
                                       nullptr);

  llvm::SmallVector<VkExtensionProperties, 0> Extensions;
  if (ExtCount == 0)
    return Extensions;

  Extensions.resize(ExtCount);
  vkEnumerateDeviceExtensionProperties(PhysicalDevice, nullptr, &ExtCount,
                                       Extensions.data());

  return Extensions;
}

static bool isExtensionSupported(
    const llvm::SmallVector<VkExtensionProperties, 0> &Extensions,
    llvm::StringRef QueryName) {
  for (const auto &Ext : Extensions) {
    if (Ext.extensionName == QueryName)
      return true;
  }
  return false;
}

#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
static constexpr VkStructureType ComputeShaderDerivativesType =
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
#endif
static constexpr VkStructureType ShaderMaximalReconvergenceType =
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;

namespace {

struct VulkanQuadFeatures {
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR ComputeDerivatives{};
#endif
  VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR MaximalReconvergence{};
  VkPhysicalDeviceShaderQuadControlFeaturesKHR QuadControl{};

  VulkanQuadFeatures(
      VkPhysicalDevice PhysicalDevice,
      const llvm::SmallVector<VkExtensionProperties, 0> &Extensions) {
    VkPhysicalDeviceFeatures2 Features{};
    Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
    if (isExtensionSupported(
            Extensions, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
      ComputeDerivatives.sType = ComputeShaderDerivativesType;
      ComputeDerivatives.pNext = Features.pNext;
      Features.pNext = &ComputeDerivatives;
    }
#endif
    if (isExtensionSupported(
            Extensions, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)) {
      MaximalReconvergence.sType = ShaderMaximalReconvergenceType;
      MaximalReconvergence.pNext = Features.pNext;
      Features.pNext = &MaximalReconvergence;
    }
    if (isExtensionSupported(Extensions,
                             VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME)) {
      QuadControl.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR;
      QuadControl.pNext = Features.pNext;
      Features.pNext = &QuadControl;
    }
    vkGetPhysicalDeviceFeatures2(PhysicalDevice, &Features);
  }

  void enable(VkPhysicalDeviceFeatures2 &Features,
              llvm::SmallVectorImpl<const char *> &Extensions,
              bool HasVulkan12) {
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
    if (ComputeDerivatives.computeDerivativeGroupQuads) {
      ComputeDerivatives.computeDerivativeGroupLinear = VK_FALSE;
      ComputeDerivatives.pNext = Features.pNext;
      Features.pNext = &ComputeDerivatives;
      Extensions.push_back(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    }
#endif
    if (MaximalReconvergence.shaderMaximalReconvergence) {
      MaximalReconvergence.pNext = Features.pNext;
      Features.pNext = &MaximalReconvergence;
      Extensions.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    }
    if (QuadControl.shaderQuadControl &&
        MaximalReconvergence.shaderMaximalReconvergence) {
      QuadControl.pNext = Features.pNext;
      Features.pNext = &QuadControl;
      Extensions.push_back(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME);
      if (!HasVulkan12)
        Extensions.push_back(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
    }
  }
};

} // namespace

static VkAttachmentLoadOp getVkLoadOp(offloadtest::LoadAction Action) {
  switch (Action) {
  case offloadtest::LoadAction::Load:
    return VK_ATTACHMENT_LOAD_OP_LOAD;
  case offloadtest::LoadAction::Clear:
    return VK_ATTACHMENT_LOAD_OP_CLEAR;
  case offloadtest::LoadAction::DontCare:
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  }
  llvm_unreachable("All LoadAction cases handled");
}

static VkAttachmentStoreOp getVkStoreOp(offloadtest::StoreAction Action) {
  switch (Action) {
  case offloadtest::StoreAction::Store:
    return VK_ATTACHMENT_STORE_OP_STORE;
  case offloadtest::StoreAction::DontCare:
    return VK_ATTACHMENT_STORE_OP_DONT_CARE;
  }
  llvm_unreachable("All StoreAction cases handled");
}

static VkRayTracingShaderGroupTypeKHR getRTGroupType(HitGroupType T) {
  switch (T) {
  case HitGroupType::Triangles:
    return VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
  case HitGroupType::Procedural:
    return VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
  }
  llvm_unreachable("All HitGroupType cases handled");
}

namespace {

struct VulkanInstance {
  VkInstance Instance;
  VkDebugUtilsMessengerEXT DebugMessenger;

  VulkanInstance(VkInstance Instance, VkDebugUtilsMessengerEXT DebugMessenger)
      : Instance(Instance), DebugMessenger(DebugMessenger) {}
  VulkanInstance(const VulkanInstance &) = delete;
  VulkanInstance(VulkanInstance &&) = delete;
  VulkanInstance &operator=(const VulkanInstance &) = delete;
  VulkanInstance &operator=(VulkanInstance &&) = delete;
  ~VulkanInstance() {
    if (DebugMessenger) {
      auto Func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
          Instance, "vkDestroyDebugUtilsMessengerEXT");
      assert(Func != nullptr);
      Func(Instance, DebugMessenger, nullptr);
    }
    vkDestroyInstance(Instance, nullptr);
  }
};

struct MeshShaderFunctions {
  PFN_vkCmdDrawMeshTasksEXT VkCmdDrawMeshTasksEXT = nullptr;

  static MeshShaderFunctions create(VkDevice Device) {
    MeshShaderFunctions Result;
    Result.VkCmdDrawMeshTasksEXT =
        (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(Device,
                                                       "vkCmdDrawMeshTasksEXT");
    return Result;
  }
};

class VulkanBuffer : public offloadtest::Buffer {
public:
  VkDevice Dev; // Needed for clean-up
  VkBuffer Buffer;
  VkBuffer CounterBuffer;
  VkDeviceMemory Memory;
  VkDeviceAddress DeviceAddress;
  std::string Name;
  BufferCreateDesc Desc;
  size_t SizeInBytes;

  VulkanBuffer(VkDevice Dev, VkBuffer Buffer, VkBuffer CounterBuffer,
               VkDeviceMemory Memory, VkDeviceAddress DeviceAddress,
               llvm::StringRef Name, BufferCreateDesc Desc, size_t SizeInBytes)
      : offloadtest::Buffer(GPUAPI::Vulkan), Dev(Dev), Buffer(Buffer),
        CounterBuffer(CounterBuffer), Memory(Memory),
        DeviceAddress(DeviceAddress), Name(Name), Desc(Desc),
        SizeInBytes(SizeInBytes) {}

  VulkanBuffer(const VulkanBuffer &) = delete;
  VulkanBuffer(VulkanBuffer &&) = delete;
  VulkanBuffer &operator=(const VulkanBuffer &) = delete;
  VulkanBuffer &operator=(VulkanBuffer &&) = delete;

  size_t getSizeInBytes() const override { return SizeInBytes; }

  size_t querySparseTileSizeInBytes(const Device & /*Dev*/) const override {
    VkMemoryRequirements MemReqs;
    vkGetBufferMemoryRequirements(Dev, Buffer, &MemReqs);
    return MemReqs.alignment;
  }

  llvm::Expected<void *> map() override {
    if (Desc.Location == MemoryLocation::GpuOnly)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Cannot map a GpuOnly buffer.");
    void *Ptr = nullptr;
    if (vkMapMemory(Dev, Memory, 0, SizeInBytes, 0, &Ptr) != VK_SUCCESS)
      return llvm::createStringError(std::errc::io_error,
                                     "Failed to map buffer.");
    // HOST_CACHED memory that is *not* HOST_COHERENT (GpuToCpu) needs explicit
    // invalidation so the CPU sees the GPU-side writes.
    if (Desc.Location == MemoryLocation::GpuToCpu) {
      VkMappedMemoryRange Range = {};
      Range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      Range.memory = Memory;
      Range.offset = 0;
      Range.size = VK_WHOLE_SIZE;
      vkInvalidateMappedMemoryRanges(Dev, 1, &Range);
    }
    return Ptr;
  }

  void unmap() override { vkUnmapMemory(Dev, Memory); }

  ~VulkanBuffer() override {
    if (CounterBuffer != nullptr)
      vkDestroyBuffer(Dev, CounterBuffer, nullptr);
    vkDestroyBuffer(Dev, Buffer, nullptr);
    vkFreeMemory(Dev, Memory, nullptr);
  }

  // Only valid when the buffer was created with VK_BUFFER_USAGE_SHADER_DEVICE_
  // ADDRESS_BIT, which the device adds whenever ray tracing is supported.
  VkDeviceAddress getDeviceAddress() const { return DeviceAddress; }

  const BufferCreateDesc &getDesc() const override { return Desc; }

  static bool classof(const offloadtest::Buffer *B) {
    return B->getAPI() == GPUAPI::Vulkan;
  }
};

class VulkanTexture : public offloadtest::Texture {
public:
  VkDevice Dev;
  VkImage Image;
  VkDeviceMemory Memory;
  // TODO:
  // RenderTarget and DepthStencil views are created at texture creation time.
  // Ideally Sampled/Storage image views would also live here, but they are
  // currently created during descriptor set setup, which determines their
  // binding layout.
  VkImageView View = VK_NULL_HANDLE;
  std::string Name;
  TextureCreateDesc Desc;
  VkImageTiling Tiling = VK_IMAGE_TILING_OPTIMAL;

  VkImageLayout PreferredLayout = VK_IMAGE_LAYOUT_GENERAL;
  VkImageSubresourceRange FullRange;
  bool IsInUndefinedLayout = true;
  uint64_t SizeInBytes;

  VulkanTexture(VkDevice Dev, VkImage Image, VkDeviceMemory Memory,
                llvm::StringRef Name, TextureCreateDesc Desc,
                VkImageLayout PreferredLayout,
                VkImageSubresourceRange FullRange, VkImageTiling Tiling,
                uint64_t SizeInBytes)
      : offloadtest::Texture(GPUAPI::Vulkan), Dev(Dev), Image(Image),
        Memory(Memory), Name(Name), Desc(Desc), Tiling(Tiling),
        PreferredLayout(PreferredLayout), FullRange(FullRange),
        SizeInBytes(SizeInBytes) {}

  ~VulkanTexture() override {
    if (View)
      vkDestroyImageView(Dev, View, nullptr);
    vkDestroyImage(Dev, Image, nullptr);
    vkFreeMemory(Dev, Memory, nullptr);
  }

  VkImageLayout preferredLayoutOrUndefined() {
    return IsInUndefinedLayout ? VK_IMAGE_LAYOUT_UNDEFINED : PreferredLayout;
  }

  TileShape querySparseTileShape(const Device & /*Dev*/) const override {
    uint32_t Count = 0;
    vkGetImageSparseMemoryRequirements(Dev, Image, &Count, nullptr);
    if (Count == 0)
      return TileShape{};
    llvm::SmallVector<VkSparseImageMemoryRequirements> Reqs(Count);
    vkGetImageSparseMemoryRequirements(Dev, Image, &Count, Reqs.data());
    const VkExtent3D G = Reqs[0].formatProperties.imageGranularity;
    return TileShape{G.width, G.height, G.depth};
  }

  const TextureCreateDesc &getDesc() const override { return Desc; }

  static bool classof(const offloadtest::Texture *T) {
    return T->getAPI() == GPUAPI::Vulkan;
  }
};

class VulkanSampler : public offloadtest::Sampler {
public:
  SamplerCreateDesc Desc;

  const SamplerCreateDesc &getDesc() const override { return Desc; }

  static bool classof(const offloadtest::Sampler *S) {
    return S->getAPI() == GPUAPI::Vulkan;
  }
};

class VulkanAccelerationStructure : public offloadtest::AccelerationStructure {
public:
  VkDevice Dev;
  VkAccelerationStructureKHR AccelStruct;
  VkBuffer Buffer;
  VkDeviceMemory Memory;
  VkDeviceAddress DeviceAddress;
  PFN_vkDestroyAccelerationStructureKHR FnDestroyAS;

  VulkanAccelerationStructure(VkDevice Dev,
                              VkAccelerationStructureKHR AccelStruct,
                              VkBuffer Buffer, VkDeviceMemory Memory,
                              VkDeviceAddress DeviceAddress,
                              PFN_vkDestroyAccelerationStructureKHR FnDestroyAS,
                              const AccelerationStructureSizes &Sizes)
      : offloadtest::AccelerationStructure(GPUAPI::Vulkan, Sizes), Dev(Dev),
        AccelStruct(AccelStruct), Buffer(Buffer), Memory(Memory),
        DeviceAddress(DeviceAddress), FnDestroyAS(FnDestroyAS) {}

  ~VulkanAccelerationStructure() override {
    if (AccelStruct != VK_NULL_HANDLE)
      FnDestroyAS(Dev, AccelStruct, nullptr);
    if (Buffer != VK_NULL_HANDLE)
      vkDestroyBuffer(Dev, Buffer, nullptr);
    if (Memory != VK_NULL_HANDLE)
      vkFreeMemory(Dev, Memory, nullptr);
  }

  VkDeviceAddress getDeviceAddress() const { return DeviceAddress; }

  static bool classof(const offloadtest::AccelerationStructure *AS) {
    return AS->getAPI() == GPUAPI::Vulkan;
  }
};

class VulkanFence : public offloadtest::Fence {
public:
  VulkanFence(VkDevice Device, VkSemaphore Semaphore, llvm::StringRef Name)
      : Name(Name), Device(Device), Semaphore(Semaphore) {}

  std::string Name;
  VkDevice Device;
  VkSemaphore Semaphore;

  static llvm::Expected<std::unique_ptr<VulkanFence>>
  create(VkDevice Device, llvm::StringRef Name) {
    VkSemaphoreTypeCreateInfo TypeCreateInfo = {};
    TypeCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    TypeCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;

    VkSemaphoreCreateInfo CreateInfo = {};
    CreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    CreateInfo.pNext = &TypeCreateInfo;

    VkSemaphore Semaphore = VK_NULL_HANDLE;
    if (auto Err = VK::toError(
            vkCreateSemaphore(Device, &CreateInfo, nullptr, &Semaphore),
            "Failed to create Semaphore."))
      return Err;

    return std::make_unique<VulkanFence>(Device, Semaphore, Name);
  }

  ~VulkanFence() { vkDestroySemaphore(Device, Semaphore, nullptr); }

  uint64_t getFenceValue() override {
    uint64_t Value = 0;
    [[maybe_unused]] const VkResult Ret =
        vkGetSemaphoreCounterValue(Device, Semaphore, &Value);
    assert(!Ret && "vkGetSemaphoreCounterValue failed but should never fail.");
    return Value;
  }

  llvm::Error waitForCompletion(uint64_t SignalValue) override {
    const llvm::TimeTraceScope Scope("WaitForCompletion", "Vulkan");
    VkSemaphoreWaitInfo WaitInfo = {};
    WaitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    WaitInfo.semaphoreCount = 1;
    WaitInfo.pSemaphores = &Semaphore;
    WaitInfo.pValues = &SignalValue;

    if (auto Err = VK::toError(vkWaitSemaphores(Device, &WaitInfo, UINT64_MAX),
                               "Failed to wait on Semaphore."))
      return Err;

    return llvm::Error::success();
  }
};

class VulkanQueue : public offloadtest::Queue {
public:
  using Queue::submit;

  VkQueue Queue = VK_NULL_HANDLE;
  uint32_t QueueFamilyIdx = 0;
  // TODO: Ensure device lifetime is managed (e.g. via shared_ptr).
  VkDevice Device = VK_NULL_HANDLE;
  std::unique_ptr<VulkanFence> SubmitFence;
  uint64_t FenceCounter = 0;
  // Batches of command buffers submitted to the GPU that may still be
  // in-flight.  VulkanCommandBuffer's destructor destroys the VkCommandPool,
  // which would invalidate any still-pending command buffers.  Each batch
  // records the fence value it signals so we can non-blockingly query
  // progress and release completed batches.
  struct InFlightBatch {
    uint64_t FenceValue;
    llvm::SmallVector<std::unique_ptr<offloadtest::CommandBuffer>> CBs;
  };
  llvm::SmallVector<InFlightBatch> InFlightBatches;

  VulkanQueue(VkQueue Q, uint32_t QueueFamilyIdx, VkDevice Device,
              std::unique_ptr<VulkanFence> SubmitFence)
      : Queue(Q), QueueFamilyIdx(QueueFamilyIdx), Device(Device),
        SubmitFence(std::move(SubmitFence)) {}

  llvm::Expected<offloadtest::SubmitResult>
  submit(llvm::SmallVector<std::unique_ptr<offloadtest::CommandBuffer>> CBs)
      override;

  llvm::Expected<offloadtest::SubmitResult>
  updateTileMappings(offloadtest::Buffer & /*Resource*/,
                     llvm::ArrayRef<TileMapping> /*Mappings*/) override {
    return llvm::createStringError(
        std::errc::not_supported,
        "Vulkan backend does not yet support tile mappings.");
  }

  llvm::Expected<offloadtest::SubmitResult>
  updateTileMappings(offloadtest::Texture & /*Resource*/,
                     llvm::ArrayRef<TileMapping> /*Mappings*/) override {
    return llvm::createStringError(
        std::errc::not_supported,
        "Vulkan backend does not yet support tile mappings.");
  }
};

class VulkanDevice; // forward decl — defined below in this same anon ns

class VulkanCommandBuffer : public offloadtest::CommandBuffer {
public:
  VkDevice Device = VK_NULL_HANDLE;
  MeshShaderFunctions MeshShaderFns;
  // Back-pointer to the owning device. Used by encoders that need access to
  // device-loaded function pointers (e.g. ray-tracing entry points) and
  // helper allocators.
  VulkanDevice *Dev = nullptr;
  // Owned per command buffer so that recording, submission, and lifetime
  // management of each command buffer are independently safe without external
  // synchronization.
  VkCommandPool CmdPool = VK_NULL_HANDLE;
  VkCommandBuffer CmdBuffer = VK_NULL_HANDLE;

  PFN_vkCmdBeginDebugUtilsLabelEXT CmdBeginDebugUtilsLabel = nullptr;
  PFN_vkCmdEndDebugUtilsLabelEXT CmdEndDebugUtilsLabel = nullptr;
  PFN_vkCmdInsertDebugUtilsLabelEXT CmdInsertDebugUtilsLabel = nullptr;

  /// Keep-alive list for Framebuffers constructed by RencderEncoders.
  llvm::SmallVector<VkFramebuffer, 4> OwnedFramebuffers;

  static llvm::Expected<std::unique_ptr<VulkanCommandBuffer>>
  create(VkDevice Device, uint32_t QueueFamilyIdx,
         PFN_vkCmdBeginDebugUtilsLabelEXT CmdBeginDebugUtilsLabel,
         PFN_vkCmdEndDebugUtilsLabelEXT CmdEndDebugUtilsLabel,
         PFN_vkCmdInsertDebugUtilsLabelEXT CmdInsertDebugUtilsLabel,
         MeshShaderFunctions MeshShaderFns) {
    auto CB = std::unique_ptr<VulkanCommandBuffer>(new VulkanCommandBuffer());
    CB->Device = Device;

    VkCommandPoolCreateInfo CmdPoolInfo = {};
    CmdPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    CmdPoolInfo.queueFamilyIndex = QueueFamilyIdx;
    CmdPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (auto Err = VK::toError(
            vkCreateCommandPool(Device, &CmdPoolInfo, nullptr, &CB->CmdPool),
            "Could not create command pool."))
      return Err;

    VkCommandBufferAllocateInfo CBufAllocInfo = {};
    CBufAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    CBufAllocInfo.commandPool = CB->CmdPool;
    CBufAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    CBufAllocInfo.commandBufferCount = 1;
    if (auto Err = VK::toError(
            vkAllocateCommandBuffers(Device, &CBufAllocInfo, &CB->CmdBuffer),
            "Could not create command buffer."))
      return Err;

    VkCommandBufferBeginInfo BufferInfo = {};
    BufferInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (auto Err = VK::toError(vkBeginCommandBuffer(CB->CmdBuffer, &BufferInfo),
                               "Could not begin command buffer."))
      return Err;

    CB->CmdBeginDebugUtilsLabel = CmdBeginDebugUtilsLabel;
    CB->CmdEndDebugUtilsLabel = CmdEndDebugUtilsLabel;
    CB->CmdInsertDebugUtilsLabel = CmdInsertDebugUtilsLabel;
    CB->MeshShaderFns = MeshShaderFns;

    return CB;
  }

  /// Pending pipeline barrier state accumulated by encoders. Lives on the
  /// command buffer because in Vulkan all encoders record into the same
  /// VkCommandBuffer.  Src tracks what prior commands produced; Dst tracks
  /// what the next command will consume.
  VkPipelineStageFlags PendingSrcStage = VK_PIPELINE_STAGE_HOST_BIT;
  VkAccessFlags PendingSrcAccess = VK_ACCESS_HOST_WRITE_BIT;
  VkPipelineStageFlags PendingDstStage = 0;
  VkAccessFlags PendingDstAccess = 0;
  llvm::SmallVector<VkImageMemoryBarrier> PendingImageTransitions;

  void addImageTransition(VkAccessFlags SrcAccessMask,
                          VkAccessFlags DstAccessMask, VkImageLayout OldLayout,
                          VkImageLayout NewLayout, VulkanTexture &Texture) {
    assert(
        NewLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
        "There should be no reason to ever transition to an undefined layout.");

    PendingImageTransitions.push_back(VkImageMemoryBarrier{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, /*sType*/
        nullptr,                                /*pNext*/
        SrcAccessMask,
        DstAccessMask,
        OldLayout,
        NewLayout,
        0, /*srcQueueFamilyIndex*/
        0, /*dstQueueFamilyIndex*/
        Texture.Image,
        Texture.FullRange,
    });

    Texture.IsInUndefinedLayout = false;
  }

  void addPendingBarrier(VkPipelineStageFlags Stage, VkAccessFlags Access) {
    PendingDstStage |= Stage;
    PendingDstAccess |= Access;
  }

  void flushBarrier() {
    if (PendingSrcStage != 0 || !PendingImageTransitions.empty()) {
      VkMemoryBarrier Barrier = {};
      Barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      Barrier.srcAccessMask = PendingSrcAccess;
      Barrier.dstAccessMask = PendingDstAccess;
      vkCmdPipelineBarrier(CmdBuffer, PendingSrcStage, PendingDstStage, 0, 1,
                           &Barrier, 0, nullptr, PendingImageTransitions.size(),
                           PendingImageTransitions.size() == 0
                               ? nullptr
                               : PendingImageTransitions.data());

      PendingImageTransitions.clear();
    }

    PendingSrcStage = PendingDstStage;
    PendingSrcAccess = PendingDstAccess;
    PendingDstStage = 0;
    PendingDstAccess = 0;
  }

  void pushDebugGroup(llvm::StringRef Label) {
    if (!CmdBeginDebugUtilsLabel)
      return;
    VkDebugUtilsLabelEXT LabelInfo = {};
    LabelInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    LabelInfo.pLabelName = Label.data();
    CmdBeginDebugUtilsLabel(CmdBuffer, &LabelInfo);
  }

  void popDebugGroup() {
    if (CmdEndDebugUtilsLabel)
      CmdEndDebugUtilsLabel(CmdBuffer);
  }

  void insertDebugSignpost(llvm::StringRef Label) {
    if (!CmdInsertDebugUtilsLabel)
      return;
    VkDebugUtilsLabelEXT LabelInfo = {};
    LabelInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    LabelInfo.pLabelName = Label.data();
    CmdInsertDebugUtilsLabel(CmdBuffer, &LabelInfo);
  }

  /// Abstract-API Buffer wrappers (e.g. AS scratch and TLAS instance array
  /// buffers) that must outlive submission. Held as unique_ptr so the wrapper
  /// destructor frees both the VkBuffer and VkDeviceMemory.
  llvm::SmallVector<std::unique_ptr<offloadtest::Buffer>> KeepAliveOwned;

  ~VulkanCommandBuffer() override {
    for (VkFramebuffer FB : OwnedFramebuffers)
      vkDestroyFramebuffer(Device, FB, nullptr);
    if (CmdPool != VK_NULL_HANDLE)
      vkDestroyCommandPool(Device, CmdPool, nullptr);
  }

  static bool classof(const CommandBuffer *CB) {
    return CB->getKind() == GPUAPI::Vulkan;
  }

  llvm::Expected<std::unique_ptr<offloadtest::ComputeEncoder>>
  createComputeEncoder() override;

  llvm::Expected<std::unique_ptr<offloadtest::RenderEncoder>>
  createRenderEncoder(const offloadtest::RenderPassBeginDesc &Desc) override;

private:
  VulkanCommandBuffer() : CommandBuffer(GPUAPI::Vulkan) {}
};

class VulkanPipelineState : public offloadtest::PipelineState {
public:
  std::string Name;
  VkDevice Dev;
  VkPipeline Pipeline;
  VkPipelineLayout Layout;
  llvm::SmallVector<VkDescriptorSetLayout> SetLayouts;
  // True for pipelines created via createPipelineRT — used by SBT / dispatch
  // code to safely downcast to VKRayTracingPipelineState.
  bool IsRayTracing = false;

  VulkanPipelineState(llvm::StringRef Name, VkDevice Dev, VkPipeline Pipeline,
                      VkPipelineLayout Layout,
                      llvm::SmallVector<VkDescriptorSetLayout> SetLayouts,
                      bool IsRT = false)
      : offloadtest::PipelineState(GPUAPI::Vulkan), Name(Name.str()), Dev(Dev),
        Pipeline(Pipeline), Layout(Layout), SetLayouts(std::move(SetLayouts)),
        IsRayTracing(IsRT) {}

  ~VulkanPipelineState() override {
    vkDestroyPipeline(Dev, Pipeline, nullptr);
    vkDestroyPipelineLayout(Dev, Layout, nullptr);
    for (VkDescriptorSetLayout L : SetLayouts)
      vkDestroyDescriptorSetLayout(Dev, L, nullptr);
  }

  static bool classof(const offloadtest::PipelineState *B) {
    return B->getAPI() == GPUAPI::Vulkan;
  }
};

/// RT pipeline state with the extra metadata needed to build a shader binding
/// table — the group-index mapping resolves SBT-record `ShaderName`s to the
/// shader-group index in this pipeline, and the per-bucket counts allow the
/// SBT builder to slice the contiguous handle blob returned by
/// `vkGetRayTracingShaderGroupHandlesKHR` into raygen / miss / hit / callable
/// regions.
class VKRayTracingPipelineState : public VulkanPipelineState {
public:
  // Maps each raygen / miss / callable shader's `EntryPoint` and each
  // hit group's `Name` to its index in the pipeline's
  // `VkRayTracingShaderGroupCreateInfoKHR[]`.
  llvm::StringMap<uint32_t> ShaderGroupIndices;

  // Group counts laid out in pipeline order: raygen, miss, hit, callable.
  uint32_t NumRaygenGroups = 0;
  uint32_t NumMissGroups = 0;
  uint32_t NumHitGroups = 0;
  uint32_t NumCallableGroups = 0;

  uint32_t totalGroupCount() const {
    return NumRaygenGroups + NumMissGroups + NumHitGroups + NumCallableGroups;
  }

  VKRayTracingPipelineState(llvm::StringRef Name, VkDevice Dev,
                            VkPipeline Pipeline, VkPipelineLayout Layout,
                            llvm::SmallVector<VkDescriptorSetLayout> SetLayouts)
      : VulkanPipelineState(Name, Dev, Pipeline, Layout, std::move(SetLayouts),
                            /*IsRT=*/true) {}

  static bool classof(const offloadtest::PipelineState *B) {
    if (B->getAPI() != GPUAPI::Vulkan)
      return false;
    return static_cast<const VulkanPipelineState *>(B)->IsRayTracing;
  }
};

class VKShaderBindingTable : public offloadtest::ShaderBindingTable {
public:
  VkDevice Dev;
  VkBuffer Buffer;
  VkDeviceMemory Memory;
  VkStridedDeviceAddressRegionKHR RaygenRegion{};
  VkStridedDeviceAddressRegionKHR MissRegion{};
  VkStridedDeviceAddressRegionKHR HitRegion{};
  VkStridedDeviceAddressRegionKHR CallableRegion{};

  VKShaderBindingTable(VkDevice Dev, VkBuffer Buffer, VkDeviceMemory Memory,
                       VkStridedDeviceAddressRegionKHR Raygen,
                       VkStridedDeviceAddressRegionKHR Miss,
                       VkStridedDeviceAddressRegionKHR Hit,
                       VkStridedDeviceAddressRegionKHR Callable)
      : offloadtest::ShaderBindingTable(GPUAPI::Vulkan), Dev(Dev),
        Buffer(Buffer), Memory(Memory), RaygenRegion(Raygen), MissRegion(Miss),
        HitRegion(Hit), CallableRegion(Callable) {}

  ~VKShaderBindingTable() override {
    vkDestroyBuffer(Dev, Buffer, nullptr);
    vkFreeMemory(Dev, Memory, nullptr);
  }

  static bool classof(const offloadtest::ShaderBindingTable *S) {
    return S->getAPI() == GPUAPI::Vulkan;
  }
};

class VKComputeEncoder : public offloadtest::ComputeEncoder {
  VulkanCommandBuffer &CB;

  void addDstBarrier(VkPipelineStageFlags DstStage, VkAccessFlags DstAccess) {
    CB.addPendingBarrier(DstStage, DstAccess);
    CB.flushBarrier();
  }

public:
  explicit VKComputeEncoder(VulkanCommandBuffer &CB)
      : ComputeEncoder(GPUAPI::Vulkan), CB(CB) {}

  ~VKComputeEncoder() override { endEncoding(); }

  static bool classof(const CommandEncoder *E) {
    return E->getAPI() == GPUAPI::Vulkan;
  }

  void pushDebugGroup(llvm::StringRef Label) override {
    CB.pushDebugGroup(Label);
  }
  void popDebugGroup() override { CB.popDebugGroup(); }
  void insertDebugSignpost(llvm::StringRef Label) override {
    CB.insertDebugSignpost(Label);
  }

  llvm::Error dispatch(const offloadtest::PipelineState &PSO,
                       uint32_t GroupCountX, uint32_t GroupCountY,
                       uint32_t GroupCountZ) override {
    const auto &VKPSO = llvm::cast<VulkanPipelineState>(PSO);
    // Include AS_READ so dispatches that issue RayQuery against a TLAS get a
    // proper hand-off from the prior AS-build's AS_WRITE.
    addDstBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                      VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    insertDebugSignpost(llvm::formatv("Dispatch [{0},{1},{2}]", GroupCountX,
                                      GroupCountY, GroupCountZ)
                            .str());
    vkCmdBindPipeline(CB.CmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      VKPSO.Pipeline);
    vkCmdDispatch(CB.CmdBuffer, GroupCountX, GroupCountY, GroupCountZ);
    return llvm::Error::success();
  }

  llvm::Error copyBufferToBuffer(offloadtest::Buffer &Src, size_t SrcOffset,
                                 offloadtest::Buffer &Dst, size_t DstOffset,
                                 size_t Size) override {
    auto &VKSrc = llvm::cast<VulkanBuffer>(Src);
    auto &VKDst = llvm::cast<VulkanBuffer>(Dst);
    VkBufferCopy Region = {};
    Region.srcOffset = SrcOffset;
    Region.dstOffset = DstOffset;
    Region.size = Size;
    addDstBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    insertDebugSignpost(llvm::formatv("CopyBuffer {0}B", Size).str());
    vkCmdCopyBuffer(CB.CmdBuffer, VKSrc.Buffer, VKDst.Buffer, 1, &Region);
    return llvm::Error::success();
  }

  llvm::Error copyBufferToTexture(offloadtest::Buffer &Src,
                                  offloadtest::Texture &Dst) override {
    auto &VKSrc = llvm::cast<VulkanBuffer>(Src);
    auto &VKDst = llvm::cast<VulkanTexture>(Dst);

    CB.addImageTransition(CB.PendingSrcAccess,                /*SrcAccessMask*/
                          VK_ACCESS_TRANSFER_WRITE_BIT,       /*DstAccessMask*/
                          VKDst.preferredLayoutOrUndefined(), /*OldLayout*/
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, /*NewLayout*/
                          VKDst);
    VKDst.IsInUndefinedLayout = false;

    CB.addPendingBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT);
    CB.flushBarrier();

    const llvm::SmallVector<VkBufferImageCopy> Regions =
        getTextureCopyRegions(VKDst.Desc);

    insertDebugSignpost(
        llvm::formatv("copyBufferToTexture {0} -> {1}", VKSrc.Name, VKDst.Name)
            .str());
    vkCmdCopyBufferToImage(CB.CmdBuffer, VKSrc.Buffer, VKDst.Image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, Regions.size(),
                           Regions.data());

    CB.addImageTransition(VK_ACCESS_TRANSFER_WRITE_BIT, /*SrcAccessMask*/
                          VK_ACCESS_NONE,               /*DstAccessMask*/
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, /*OldLayout*/
                          VKDst.preferredLayoutOrUndefined(),   /*NewLayout*/
                          VKDst);

    return llvm::Error::success();
  }

  llvm::Error copyCounterToBuffer(offloadtest::Buffer &Src,
                                  offloadtest::Buffer &Dst) override {
    auto &VKSrc = llvm::cast<VulkanBuffer>(Src);
    auto &VKDst = llvm::cast<VulkanBuffer>(Dst);

    if (!VKSrc.Desc.HasCounter)
      return llvm::createStringError(
          "Counter resource passed does not hvae a counter.");

    const VkBufferCopy Region{
        0,               /*srcOffset*/
        0,               /*dstOffset*/
        sizeof(uint32_t) /*size*/
    };
    addDstBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    insertDebugSignpost("copyCounterToBuffer 4B");
    vkCmdCopyBuffer(CB.CmdBuffer, VKSrc.CounterBuffer, VKDst.Buffer, 1,
                    &Region);
    return llvm::Error::success();
  }

  llvm::Error copyTextureToBuffer(offloadtest::Texture &Src,
                                  offloadtest::Buffer &Dst) override {
    auto &VKSrc = llvm::cast<VulkanTexture>(Src);
    auto &VKDst = llvm::cast<VulkanBuffer>(Dst);

    CB.addImageTransition(CB.PendingSrcAccess,                /*SrcAccessMask*/
                          VK_ACCESS_TRANSFER_READ_BIT,        /*DstAccessMask*/
                          VKSrc.preferredLayoutOrUndefined(), /*OldLayout*/
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, /*NewLayout*/
                          VKSrc);
    VKSrc.IsInUndefinedLayout = false;

    CB.addPendingBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT);
    CB.flushBarrier();

    insertDebugSignpost(
        llvm::formatv("copyTextureToBuffer {0} -> {1}", VKSrc.Name, VKDst.Name)
            .str());
    const llvm::SmallVector<VkBufferImageCopy> Regions =
        getTextureCopyRegions(VKSrc.Desc);
    vkCmdCopyImageToBuffer(CB.CmdBuffer, VKSrc.Image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VKDst.Buffer,
                           Regions.size(), Regions.data());

    CB.addImageTransition(VK_ACCESS_TRANSFER_READ_BIT, /*SrcAccessMask*/
                          VK_ACCESS_NONE,              /*DstAccessMask*/
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, /*OldLayout*/
                          VKSrc.preferredLayoutOrUndefined(),   /*NewLayout*/
                          VKSrc);

    return llvm::Error::success();
  }

  llvm::Error resolveTexture(offloadtest::Texture &Src,
                             offloadtest::Texture &Dst) override {
    if (auto Err = validateResolve(Src, Dst))
      return Err;
    if (isDepthFormat(Src.getDesc().Fmt))
      return llvm::createStringError(
          std::errc::not_supported,
          "vkCmdResolveImage only supports color images.");

    auto &VKSrc = llvm::cast<VulkanTexture>(Src);
    auto &VKDst = llvm::cast<VulkanTexture>(Dst);

    CB.addImageTransition(CB.PendingSrcAccess,                /*SrcAccessMask*/
                          VK_ACCESS_TRANSFER_READ_BIT,        /*DstAccessMask*/
                          VKSrc.preferredLayoutOrUndefined(), /*OldLayout*/
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, /*NewLayout*/
                          VKSrc);
    CB.addImageTransition(CB.PendingSrcAccess,                /*SrcAccessMask*/
                          VK_ACCESS_TRANSFER_WRITE_BIT,       /*DstAccessMask*/
                          VKDst.preferredLayoutOrUndefined(), /*OldLayout*/
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, /*NewLayout*/
                          VKDst);

    CB.addPendingBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT);
    CB.flushBarrier();

    VkImageResolve Region = {};
    Region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    Region.srcSubresource.layerCount = 1;
    Region.dstSubresource = Region.srcSubresource;
    Region.extent = {VKSrc.Desc.Width, VKSrc.Desc.Height, 1};

    insertDebugSignpost(
        llvm::formatv("resolveTexture {0} -> {1}", VKSrc.Name, VKDst.Name)
            .str());
    vkCmdResolveImage(CB.CmdBuffer, VKSrc.Image,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VKDst.Image,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &Region);

    CB.addImageTransition(VK_ACCESS_TRANSFER_READ_BIT, /*SrcAccessMask*/
                          VK_ACCESS_NONE,              /*DstAccessMask*/
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, /*OldLayout*/
                          VKSrc.preferredLayoutOrUndefined(),   /*NewLayout*/
                          VKSrc);
    CB.addImageTransition(VK_ACCESS_TRANSFER_WRITE_BIT, /*SrcAccessMask*/
                          VK_ACCESS_NONE,               /*DstAccessMask*/
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, /*OldLayout*/
                          VKDst.preferredLayoutOrUndefined(),   /*NewLayout*/
                          VKDst);

    return llvm::Error::success();
  }

  // Defined out-of-line below — needs VulkanDevice's full type for access to
  // the device-loaded ray-tracing entry points and helpers.
  llvm::Error batchBuildAS(llvm::ArrayRef<ASBuildItem> Items) override;

  // Defined out-of-line below — needs VulkanDevice for the RT pipeline
  // entry points and VKRayTracingPipelineState's full type.
  llvm::Error dispatchRays(const PipelineState &PSO,
                           const ShaderBindingTable &SBT, uint32_t Width,
                           uint32_t Height, uint32_t Depth) override;

protected:
  void endEncodingImpl() override { popDebugGroup(); }
};

class VulkanRenderPass final : public offloadtest::RenderPass {
public:
  VkDevice Dev;
  VkRenderPass Handle;
  offloadtest::RenderPassDesc Desc;

  VulkanRenderPass(VkDevice Dev, VkRenderPass Handle,
                   offloadtest::RenderPassDesc Desc)
      : RenderPass(GPUAPI::Vulkan), Dev(Dev), Handle(Handle),
        Desc(std::move(Desc)) {}

  ~VulkanRenderPass() override {
    if (Handle != VK_NULL_HANDLE)
      vkDestroyRenderPass(Dev, Handle, nullptr);
  }

  static bool classof(const offloadtest::RenderPass *RP) {
    return RP->getAPI() == GPUAPI::Vulkan;
  }
};

class VulkanRenderEncoder : public offloadtest::RenderEncoder {
  VulkanCommandBuffer &CB;
  offloadtest::RenderPassBeginDesc Desc;

  // Encoder contract: viewport and scissor must both be set before draw().
  bool ViewportSet = false;
  bool ScissorSet = false;

public:
  VulkanRenderEncoder(VulkanCommandBuffer &CB,
                      const offloadtest::RenderPassBeginDesc &Desc)
      : RenderEncoder(GPUAPI::Vulkan), CB(CB), Desc(Desc) {
    pushDebugGroup("RenderEncoder");
  }
  VulkanRenderEncoder(const VulkanRenderEncoder &CB) = delete;
  VulkanRenderEncoder(VulkanRenderEncoder &&CB) = delete;
  VulkanRenderEncoder &operator=(VulkanRenderEncoder &CB) = delete;
  VulkanRenderEncoder &operator=(const VulkanRenderEncoder &&CB) = delete;

  ~VulkanRenderEncoder() override { endEncoding(); }

  static bool classof(const CommandEncoder *E) {
    return E->getAPI() == GPUAPI::Vulkan;
  }

  void pushDebugGroup(llvm::StringRef Label) override {
    CB.pushDebugGroup(Label);
  }
  void popDebugGroup() override { CB.popDebugGroup(); }
  void insertDebugSignpost(llvm::StringRef Label) override {
    CB.insertDebugSignpost(Label);
  }

  void setViewports(llvm::ArrayRef<offloadtest::Viewport> VPs) override {
    assert(!VPs.empty() && "At least one viewport is required.");
    assert(VPs.size() <= offloadtest::MaxViewports &&
           "Viewport count exceeds the guaranteed Vulkan maxViewports.");
    llvm::SmallVector<VkViewport, offloadtest::MaxViewports> VKVPs;
    for (const offloadtest::Viewport &VP : VPs) {
      // Flip framebuffer Y to match D3D12 and Metal clip-space winding.
      VKVPs.push_back({VP.X, VP.Y + VP.Height, VP.Width, -VP.Height,
                       VP.MinDepth, VP.MaxDepth});
    }
    vkCmdSetViewport(CB.CmdBuffer, 0, static_cast<uint32_t>(VKVPs.size()),
                     VKVPs.data());
    ViewportSet = true;
  }

  void setScissors(llvm::ArrayRef<offloadtest::ScissorRect> Rects) override {
    assert(!Rects.empty() && "At least one scissor rectangle is required.");
    assert(Rects.size() <= offloadtest::MaxViewports &&
           "Scissor count exceeds the guaranteed Vulkan maxViewports.");
    llvm::SmallVector<VkRect2D, offloadtest::MaxViewports> VKRects;
    for (const offloadtest::ScissorRect &Rect : Rects)
      VKRects.push_back({{Rect.X, Rect.Y}, {Rect.Width, Rect.Height}});
    vkCmdSetScissor(CB.CmdBuffer, 0, static_cast<uint32_t>(VKRects.size()),
                    VKRects.data());
    ScissorSet = true;
  }

  void setVertexBuffer(uint32_t Slot, offloadtest::Buffer *VB, size_t Offset,
                       uint32_t /*Stride*/) override {
    // Stride is needed in DX12 at binding time, ignore parameter here.
    assert(Slot == 0 && "Pipeline vertex input only describes binding 0");
    if (VB) {
      VkBuffer Handle = llvm::cast<VulkanBuffer>(*VB).Buffer;
      const VkDeviceSize VKOffset = Offset;
      vkCmdBindVertexBuffers(CB.CmdBuffer, Slot, 1, &Handle, &VKOffset);
    } else {
      VkBuffer NullBuf = VK_NULL_HANDLE;
      const VkDeviceSize Zero = 0;
      vkCmdBindVertexBuffers(CB.CmdBuffer, Slot, 1, &NullBuf, &Zero);
    }
  }

  llvm::Error drawInstanced(const offloadtest::PipelineState &PSO,
                            uint32_t VertexCount, uint32_t InstanceCount,
                            uint32_t FirstVertex,
                            uint32_t FirstInstance) override {
    if (!ViewportSet)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Viewport must be set before drawing.");
    if (!ScissorSet)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Scissor must be set before drawing.");

    const auto &VKPSO = llvm::cast<VulkanPipelineState>(PSO);
    vkCmdBindPipeline(CB.CmdBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      VKPSO.Pipeline);
    vkCmdDraw(CB.CmdBuffer, VertexCount, InstanceCount, FirstVertex,
              FirstInstance);
    return llvm::Error::success();
  }

  llvm::Error dispatchMesh(const offloadtest::PipelineState &PSO,
                           uint32_t GroupCountX, uint32_t GroupCountY,
                           uint32_t GroupCountZ) override {
    if (!ViewportSet)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Viewport must be set before drawing.");
    if (!ScissorSet)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Scissor must be set before drawing.");

    const auto &VKPSO = llvm::cast<VulkanPipelineState>(PSO);
    vkCmdBindPipeline(CB.CmdBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      VKPSO.Pipeline);
    CB.MeshShaderFns.VkCmdDrawMeshTasksEXT(CB.CmdBuffer, GroupCountX,
                                           GroupCountY, GroupCountZ);
    return llvm::Error::success();
  }

protected:
  void endEncodingImpl() override {
    vkCmdEndRenderPass(CB.CmdBuffer);

    for (size_t I = 0; I < Desc.ColorAttachments.size(); ++I) {
      auto &Tex = llvm::cast<VulkanTexture>(*Desc.ColorAttachments[I]);
      CB.addImageTransition(
          VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, /*SrcAccessMask*/
          CB.PendingSrcAccess,                      /*DstAccessMask*/
          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, /*OldLayout*/
          Tex.PreferredLayout,                      /*NewLayout*/
          Tex);
    }

    if (Desc.DepthStencil) {
      auto &Tex = llvm::cast<VulkanTexture>(*Desc.DepthStencil);
      CB.addImageTransition(
          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, /*SrcAccessMask*/
          CB.PendingSrcAccess,                              /*DstAccessMask*/
          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, /*OldLayout*/
          Tex.PreferredLayout,                              /*NewLayout*/
          Tex);
    }

    popDebugGroup();
  }
};

class VulkanDevice : public offloadtest::Device {
  // VKComputeEncoder needs access to the device's RT entry points and the
  // raw VkDevice handle to record acceleration-structure build commands.
  friend class VKComputeEncoder;

private:
  std::shared_ptr<VulkanInstance> Instance;
  VkPhysicalDevice PhysicalDevice = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties Props;
  VkPhysicalDeviceProperties2 Props2;
  VkPhysicalDeviceFloatControlsProperties FloatControlProp;
  VkPhysicalDeviceDriverProperties DriverProps;
  VkDevice Device = VK_NULL_HANDLE;
  VulkanQueue GraphicsQueue;
  Capabilities Caps;
  using LayerVector = llvm::SmallVector<VkLayerProperties, 0>;
  LayerVector InstanceLayers;
  using ExtensionVector = llvm::SmallVector<VkExtensionProperties, 0>;
  ExtensionVector DeviceExtensions;

  // Debug utils function pointers, resolved once per device.
  PFN_vkCmdBeginDebugUtilsLabelEXT CmdBeginDebugUtilsLabel = nullptr;
  PFN_vkCmdEndDebugUtilsLabelEXT CmdEndDebugUtilsLabel = nullptr;
  PFN_vkCmdInsertDebugUtilsLabelEXT CmdInsertDebugUtilsLabel = nullptr;
  MeshShaderFunctions MeshShaderFns;

  bool HasASSupport = false;
  bool HasRTPipelineSupport = false;
  bool HasDescriptorIndexing = false;
  bool HasMutableDescriptorType = false;
  bool HasFragmentShadingRateSupport = false;
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
  PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR
      GetPhysicalDeviceFragmentShadingRates = nullptr;
#endif
  struct ASFunctions {
    PFN_vkCreateAccelerationStructureKHR Create = nullptr;
    PFN_vkDestroyAccelerationStructureKHR Destroy = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR GetBuildSizes = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR GetDeviceAddress = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR CmdBuild = nullptr;
  };
  ASFunctions AS;
  struct RTPipelineFunctions {
    PFN_vkCreateRayTracingPipelinesKHR CreatePipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR GetGroupHandles = nullptr;
    PFN_vkCmdTraceRaysKHR CmdTraceRays = nullptr;
  };
  RTPipelineFunctions RT;
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR RTPipelineProps{};

  struct BufferRef {
    VkBuffer Buffer;
    VkDeviceMemory Memory;
  };

  struct ImageRef {
    VkImage Image;
    VkSampler Sampler;
    VkDeviceMemory Memory;
  };

  struct ResourceRef {
    explicit ResourceRef(BufferRef H, BufferRef D) : Host(H), Device(D) {}
    explicit ResourceRef(BufferRef H, ImageRef I) : Host(H), Image(I) {}
    explicit ResourceRef(VulkanAccelerationStructure *AS) : AS(AS) {}

    BufferRef Host{};
    BufferRef Device{};
    ImageRef Image{};
    // AS-only; mutually exclusive with the buffer/image fields above.
    VulkanAccelerationStructure *AS = nullptr;
  };

  struct ResourceBundle {
    ResourceBundle(VkDescriptorType DescriptorType, uint64_t Size,
                   CPUBuffer *BufferPtr)
        : DescriptorType(DescriptorType), Size(Size), BufferPtr(BufferPtr) {}

    bool isImage() const {
      return DescriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
             DescriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
             DescriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }

    bool isSampler() const {
      return DescriptorType == VK_DESCRIPTOR_TYPE_SAMPLER;
    }

    bool isAccelerationStructure() const {
      return DescriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    }

    bool isBuffer() const {
      return DescriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
             DescriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
             DescriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
             DescriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    }

    bool isReadWrite() const {
      return DescriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
             DescriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
             DescriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    }

    uint32_t size() const { return BufferPtr->size(); }

    VkDescriptorType DescriptorType;
    uint64_t Size;
    CPUBuffer *BufferPtr;
    VkImageLayout ImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    llvm::SmallVector<ResourceRef> ResourceRefs;
    llvm::SmallVector<ResourceRef> CounterResourceRefs;
  };

  struct InvocationState {
    std::unique_ptr<VulkanCommandBuffer> CB;
    VkDescriptorPool Pool = VK_NULL_HANDLE;
    DescriptorHeapLayout HeapLayout;

    std::unique_ptr<PipelineState> Pipeline;
    // Lifetime-tied to the pipeline; only set for RT pipelines.
    std::unique_ptr<offloadtest::ShaderBindingTable> SBT;

    std::unique_ptr<offloadtest::RenderPass> RenderPass;
    std::unique_ptr<offloadtest::Texture> RenderTarget;
    std::unique_ptr<offloadtest::Texture> ResolveTarget;
    std::unique_ptr<offloadtest::Buffer> RTReadback;
    std::unique_ptr<offloadtest::Texture> DepthStencil;
    std::unique_ptr<offloadtest::Buffer> VB;

    llvm::SmallVector<ResourceBundle> Resources;
    llvm::SmallVector<VkDescriptorSet> DescriptorSets;
    llvm::SmallVector<VkBufferView> BufferViews;
    llvm::SmallVector<VkImageView> ImageViews;

    // Parallel-indexed to `P.AccelStructs.BLAS`.
    llvm::SmallVector<std::unique_ptr<offloadtest::AccelerationStructure>>
        BLASes;
    // Keyed by `TLASDesc::Name`; each value holds `TLASDesc::ArraySize`
    // handles (one per descriptor-array element).
    llvm::StringMap<
        llvm::SmallVector<std::unique_ptr<offloadtest::AccelerationStructure>>>
        TLASes;
    // Vertex/index buffers consumed during AS builds; must outlive submission.
    llvm::SmallVector<std::unique_ptr<offloadtest::Buffer>> ASInputBuffers;
  };

public:
  static llvm::Expected<std::unique_ptr<VulkanDevice>>
  create(std::shared_ptr<VulkanInstance> Instance,
         VkPhysicalDevice PhysicalDevice,
         llvm::SmallVector<VkLayerProperties, 0> InstanceLayers) {
    VkPhysicalDeviceProperties Props;
    vkGetPhysicalDeviceProperties(PhysicalDevice, &Props);

    // Find a queue family that supports both graphics and compute.
    uint32_t QueueCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(PhysicalDevice, &QueueCount,
                                             nullptr);
    if (QueueCount == 0)
      return llvm::createStringError(std::errc::no_such_device,
                                     "No queue families reported.");

    const std::unique_ptr<VkQueueFamilyProperties[]> QueueFamilyProps(
        new VkQueueFamilyProperties[QueueCount]);
    vkGetPhysicalDeviceQueueFamilyProperties(PhysicalDevice, &QueueCount,
                                             QueueFamilyProps.get());

    std::optional<uint32_t> SelectedIdx;
    for (uint32_t I = 0; I < QueueCount; ++I) {
      const VkQueueFlags Flags = QueueFamilyProps[I].queueFlags;
      // Prefer family supporting both GRAPHICS and COMPUTE
      if ((Flags & VK_QUEUE_GRAPHICS_BIT) && (Flags & VK_QUEUE_COMPUTE_BIT)) {
        SelectedIdx = static_cast<int>(I);
        break;
      }
    }

    if (!SelectedIdx)
      return llvm::createStringError(std::errc::no_such_device,
                                     "No suitable queue family found.");

    const uint32_t QueueFamilyIdx = *SelectedIdx;

    VkDeviceQueueCreateInfo QueueInfo = {};
    const float QueuePriority = 1.0f;
    QueueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    QueueInfo.queueFamilyIndex = QueueFamilyIdx;
    QueueInfo.queueCount = 1;
    QueueInfo.pQueuePriorities = &QueuePriority;

    VkDeviceCreateInfo DeviceInfo = {};
    DeviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    DeviceInfo.queueCreateInfoCount = 1;
    DeviceInfo.pQueueCreateInfos = &QueueInfo;

    const VulkanDevice::ExtensionVector AvailableDeviceExtensions =
        queryDeviceExtensions(PhysicalDevice);
    const bool HasVulkan12 =
        Props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0);
    const bool HasVulkan13 =
        Props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0);
#ifdef VK_VERSION_1_4
    const bool HasVulkan14 =
        Props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 4, 0);
#endif

    VkPhysicalDeviceFeatures2 Features{};
    Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan11Features Features11{};
    Features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features Features12{};
    Features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features Features13{};
    Features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
#ifdef VK_VERSION_1_4
    VkPhysicalDeviceVulkan14Features Features14{};
    Features14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
#endif

    Features.pNext = &Features11;
    if (HasVulkan12)
      Features11.pNext = &Features12;
    if (HasVulkan13)
      Features12.pNext = &Features13;
#ifdef VK_VERSION_1_4
    if (HasVulkan14)
      Features13.pNext = &Features14;
#endif

    llvm::SmallVector<const char *> EnabledDeviceExtensions;

    if (isExtensionSupported(AvailableDeviceExtensions,
                             VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME))
      EnabledDeviceExtensions.push_back(
          VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME);

#ifdef VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME
    if (isExtensionSupported(AvailableDeviceExtensions,
                             VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME))
      EnabledDeviceExtensions.push_back(
          VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
#endif

#ifdef VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME
    const bool HasShaderImageAtomicInt64Ext =
        isExtensionSupported(AvailableDeviceExtensions,
                             VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT
        FeaturesImageAtomicInt64{};
    if (HasShaderImageAtomicInt64Ext) {
      FeaturesImageAtomicInt64.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;
      FeaturesImageAtomicInt64.pNext = Features.pNext;
      Features.pNext = &FeaturesImageAtomicInt64;
    }
#endif

    bool HasShaderAtomicFloatExt = isExtensionSupported(
        AvailableDeviceExtensions, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT SupportedAtomicFloat{};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT EnabledAtomicFloat{};
    if (HasShaderAtomicFloatExt) {
      // Probe on a separate chain: float atomics are optional per-type, thus
      // an extension with both 32-bit bools false is dropped, not an error.
      SupportedAtomicFloat.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
      VkPhysicalDeviceFeatures2 ProbeFeatures{};
      ProbeFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      ProbeFeatures.pNext = &SupportedAtomicFloat;
      vkGetPhysicalDeviceFeatures2(PhysicalDevice, &ProbeFeatures);
      HasShaderAtomicFloatExt =
          SupportedAtomicFloat.shaderSharedFloat32Atomics ||
          SupportedAtomicFloat.shaderBufferFloat32Atomics;
    }

#ifdef VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME
    const bool HasFragmentShaderBarycentricExt =
        isExtensionSupported(AvailableDeviceExtensions,
                             VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR
        FeaturesFragmentShaderBarycentric{};
    if (HasFragmentShaderBarycentricExt) {
      FeaturesFragmentShaderBarycentric.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
      FeaturesFragmentShaderBarycentric.pNext = Features.pNext;
      Features.pNext = &FeaturesFragmentShaderBarycentric;
    }
#endif
#ifdef VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME
    const bool HasShaderLongVectorExt = isExtensionSupported(
        AvailableDeviceExtensions, VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME);
    VkPhysicalDeviceShaderLongVectorFeaturesEXT FeaturesLongVector{};
    if (HasShaderLongVectorExt) {
      FeaturesLongVector.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_FEATURES_EXT;
      FeaturesLongVector.pNext = Features.pNext;
      Features.pNext = &FeaturesLongVector;
    }
#endif
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    const bool HasFragmentShadingRateExt = isExtensionSupported(
        AvailableDeviceExtensions, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR
        SupportedFragmentShadingRate{};
    if (HasFragmentShadingRateExt) {
      SupportedFragmentShadingRate.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
      VkPhysicalDeviceFeatures2 ProbeFeatures{};
      ProbeFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      ProbeFeatures.pNext = &SupportedFragmentShadingRate;
      vkGetPhysicalDeviceFeatures2(PhysicalDevice, &ProbeFeatures);
    }
#endif

    const bool HasMeshShader = isExtensionSupported(
        AvailableDeviceExtensions, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    VkPhysicalDeviceMeshShaderFeaturesEXT MeshFeatures{};
    if (HasMeshShader) {
      MeshFeatures.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
      MeshFeatures.pNext = Features.pNext;
      Features.pNext = &MeshFeatures;
    }

    const bool HasMutableDescriptorTypeExt =
        isExtensionSupported(AvailableDeviceExtensions,
                             VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME);
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT
        MutableDescriptorFeatures{};
    if (HasMutableDescriptorTypeExt) {
      MutableDescriptorFeatures.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
      MutableDescriptorFeatures.pNext = Features.pNext;
      Features.pNext = &MutableDescriptorFeatures;
    }

    const bool HasASExts =
        isExtensionSupported(AvailableDeviceExtensions,
                             VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        isExtensionSupported(AvailableDeviceExtensions,
                             VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) &&
        // bufferDeviceAddress is core in Vulkan 1.2; on 1.1 we need the ext.
        (HasVulkan12 ||
         isExtensionSupported(AvailableDeviceExtensions,
                              VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME));
    const bool HasRayQueryExt =
        HasASExts && isExtensionSupported(AvailableDeviceExtensions,
                                          VK_KHR_RAY_QUERY_EXTENSION_NAME);
    const bool HasRayTracingPipelineExt =
        HasASExts &&
        isExtensionSupported(AvailableDeviceExtensions,
                             VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);

    VkPhysicalDeviceAccelerationStructureFeaturesKHR ASFeatures{};
    // On Vulkan 1.1 we need a separate BDA features struct; on 1.2+
    // bufferDeviceAddress lives in VkPhysicalDeviceVulkan12Features which is
    // already in the chain, and adding a duplicate is a validation error.
    VkPhysicalDeviceBufferDeviceAddressFeatures BDAFeatures{};
    VkPhysicalDeviceRayQueryFeaturesKHR RayQueryFeatures{};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR RTPipelineFeatures{};
    if (HasASExts) {
      ASFeatures.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
      ASFeatures.pNext = Features.pNext;
      Features.pNext = &ASFeatures;
      if (!HasVulkan12) {
        BDAFeatures.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        BDAFeatures.pNext = Features.pNext;
        Features.pNext = &BDAFeatures;
      }
      if (HasRayQueryExt) {
        RayQueryFeatures.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        RayQueryFeatures.pNext = Features.pNext;
        Features.pNext = &RayQueryFeatures;
      }
      if (HasRayTracingPipelineExt) {
        RTPipelineFeatures.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        RTPipelineFeatures.pNext = Features.pNext;
        Features.pNext = &RTPipelineFeatures;
      }
    }

    vkGetPhysicalDeviceFeatures2(PhysicalDevice, &Features);

    VulkanQuadFeatures QuadFeatures(PhysicalDevice, AvailableDeviceExtensions);
    QuadFeatures.enable(Features, EnabledDeviceExtensions, HasVulkan12);

    // For every extension chained above we verify that its gating feature bool
    // came back true; if it didn't, return a descriptive error rather than
    // letting vkCreateDevice raise the generic VK_ERROR_FEATURE_NOT_PRESENT.
    // If this ever fires on a real driver, make the check infallible: either
    // splice the struct back out of pNext or treat the feature as unsupported
    // down below (skip the matching extension push).
    if (HasMeshShader) {
      if (!MeshFeatures.taskShader)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports taskShader=0",
            VK_EXT_MESH_SHADER_EXTENSION_NAME);
      if (!MeshFeatures.meshShader)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports meshShader=0",
            VK_EXT_MESH_SHADER_EXTENSION_NAME);
      // primitiveFragmentShadingRateMeshShader depends on
      // primitiveFragmentShadingRate (VUID-...-07033), which we don't enable.
      MeshFeatures.multiviewMeshShader = 0;
      MeshFeatures.primitiveFragmentShadingRateMeshShader = 0;
      MeshFeatures.meshShaderQueries = 0;
      EnabledDeviceExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    }

    if (HasMutableDescriptorTypeExt) {
      if (!MutableDescriptorFeatures.mutableDescriptorType)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports mutableDescriptorType=0",
            VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME);
      EnabledDeviceExtensions.push_back(
          VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME);
    }

#ifdef VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME
    if (HasShaderImageAtomicInt64Ext) {
      if (!FeaturesImageAtomicInt64.shaderImageInt64Atomics)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports shaderImageInt64Atomics=0",
            VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
      FeaturesImageAtomicInt64.sparseImageInt64Atomics = 0;
      EnabledDeviceExtensions.push_back(
          VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
    }
#endif

    if (HasShaderAtomicFloatExt) {
      // Copy only the two bools the probe reported; the rest stay zero. This
      // joins the chain after the query, which would overwrite these fields.
      EnabledAtomicFloat.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
      EnabledAtomicFloat.shaderSharedFloat32Atomics =
          SupportedAtomicFloat.shaderSharedFloat32Atomics;
      EnabledAtomicFloat.shaderBufferFloat32Atomics =
          SupportedAtomicFloat.shaderBufferFloat32Atomics;
      EnabledAtomicFloat.pNext = Features.pNext;
      Features.pNext = &EnabledAtomicFloat;
      EnabledDeviceExtensions.push_back(
          VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }

#ifdef VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME
    if (HasFragmentShaderBarycentricExt) {
      if (!FeaturesFragmentShaderBarycentric.fragmentShaderBarycentric)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports fragmentShaderBarycentric=0",
            VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
      EnabledDeviceExtensions.push_back(
          VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    }
#endif
#ifdef VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME
    if (HasShaderLongVectorExt) {
      if (!FeaturesLongVector.longVector)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports longVector=0",
            VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME);
      EnabledDeviceExtensions.push_back(
          VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME);
    }
#endif
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR EnabledFragmentShadingRate{};
    const bool EnableFragmentShadingRate =
        HasFragmentShadingRateExt &&
        SupportedFragmentShadingRate.pipelineFragmentShadingRate;
    if (EnableFragmentShadingRate) {
      EnabledFragmentShadingRate.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
      EnabledFragmentShadingRate.pipelineFragmentShadingRate = VK_TRUE;
      EnabledFragmentShadingRate.pNext = Features.pNext;
      Features.pNext = &EnabledFragmentShadingRate;
      EnabledDeviceExtensions.push_back(
          VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    }
#endif

    if (HasASExts) {
      if (!ASFeatures.accelerationStructure)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports accelerationStructure=0",
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
      const bool HasBDA = HasVulkan12 ? Features12.bufferDeviceAddress
                                      : BDAFeatures.bufferDeviceAddress;
      if (!HasBDA)
        return llvm::createStringError(
            std::errc::not_supported,
            "Device advertises %s but reports bufferDeviceAddress=0",
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
      // Enable only the base feature; capture-replay / indirect-build /
      // host-commands / updateAfterBind aren't used by these tests.
      ASFeatures.accelerationStructureCaptureReplay = 0;
      ASFeatures.accelerationStructureIndirectBuild = 0;
      ASFeatures.accelerationStructureHostCommands = 0;
      ASFeatures.descriptorBindingAccelerationStructureUpdateAfterBind = 0;
      if (!HasVulkan12) {
        BDAFeatures.bufferDeviceAddressCaptureReplay = 0;
        BDAFeatures.bufferDeviceAddressMultiDevice = 0;
      }
      EnabledDeviceExtensions.push_back(
          VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
      EnabledDeviceExtensions.push_back(
          VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
      if (!HasVulkan12)
        EnabledDeviceExtensions.push_back(
            VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
      if (HasRayQueryExt) {
        if (!RayQueryFeatures.rayQuery)
          return llvm::createStringError(
              std::errc::not_supported,
              "Device advertises %s but reports rayQuery=0",
              VK_KHR_RAY_QUERY_EXTENSION_NAME);
        EnabledDeviceExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
      }
      if (HasRayTracingPipelineExt) {
        if (!RTPipelineFeatures.rayTracingPipeline)
          return llvm::createStringError(
              std::errc::not_supported,
              "Device advertises %s but reports rayTracingPipeline=0",
              VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        // Only the base feature is needed for DispatchRays. Capture-replay /
        // trace-rays-indirect / chained-mode aren't used.
        RTPipelineFeatures.rayTracingPipelineShaderGroupHandleCaptureReplay = 0;
        RTPipelineFeatures
            .rayTracingPipelineShaderGroupHandleCaptureReplayMixed = 0;
        RTPipelineFeatures.rayTracingPipelineTraceRaysIndirect = 0;
        RTPipelineFeatures.rayTraversalPrimitiveCulling = 0;
        EnabledDeviceExtensions.push_back(
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
      }
    }

    DeviceInfo.enabledExtensionCount =
        static_cast<uint32_t>(EnabledDeviceExtensions.size());
    DeviceInfo.ppEnabledExtensionNames = EnabledDeviceExtensions.data();
    DeviceInfo.pEnabledFeatures = &Features.features;
    DeviceInfo.pNext = Features.pNext;

    VkDevice Device = VK_NULL_HANDLE;
    if (auto Err = VK::toError(
            vkCreateDevice(PhysicalDevice, &DeviceInfo, nullptr, &Device),
            "Could not create Vulkan logical device."))
      return Err;
    VkQueue DeviceQueue = VK_NULL_HANDLE;
    vkGetDeviceQueue(Device, QueueFamilyIdx, 0, &DeviceQueue);

    auto SubmitFenceOrErr = VulkanFence::create(Device, "QueueSubmitFence");
    if (!SubmitFenceOrErr)
      return SubmitFenceOrErr.takeError();
    VulkanQueue GraphicsQueue(DeviceQueue, QueueFamilyIdx, Device,
                              std::move(*SubmitFenceOrErr));

    auto Dev = std::make_unique<VulkanDevice>(
        Instance, PhysicalDevice, Props, Device, std::move(GraphicsQueue),
        std::move(InstanceLayers), std::move(AvailableDeviceExtensions));

    // Directly indexed resources are bound as sparsely populated unbounded
    // arrays, which needs the descriptor indexing features core since 1.2.
    Dev->HasDescriptorIndexing = HasVulkan12 &&
                                 Features12.runtimeDescriptorArray &&
                                 Features12.descriptorBindingPartiallyBound;
    Dev->HasMutableDescriptorType = HasMutableDescriptorTypeExt;
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    Dev->HasFragmentShadingRateSupport = EnableFragmentShadingRate;
    if (EnableFragmentShadingRate) {
      Dev->GetPhysicalDeviceFragmentShadingRates =
          reinterpret_cast<PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR>(
              vkGetInstanceProcAddr(
                  Instance->Instance,
                  "vkGetPhysicalDeviceFragmentShadingRatesKHR"));
      if (!Dev->GetPhysicalDeviceFragmentShadingRates)
        return llvm::createStringError(
            std::errc::function_not_supported,
            "Failed to load vkGetPhysicalDeviceFragmentShadingRatesKHR.");
    }
#endif

    // Load acceleration-structure and ray-tracing-pipeline function pointers
    // after device creation. These two feature sets are independent; the RT
    // pipeline path needs AS as a prerequisite, but AS-only support (ray
    // query in compute) is a complete configuration on its own.
    if (HasASExts) {
      Dev->HasASSupport = true;
      Dev->AS.Create = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
          vkGetDeviceProcAddr(Device, "vkCreateAccelerationStructureKHR"));
      Dev->AS.Destroy = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
          vkGetDeviceProcAddr(Device, "vkDestroyAccelerationStructureKHR"));
      Dev->AS.GetBuildSizes =
          reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
              vkGetDeviceProcAddr(Device,
                                  "vkGetAccelerationStructureBuildSizesKHR"));
      Dev->AS.GetDeviceAddress =
          reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
              vkGetDeviceProcAddr(
                  Device, "vkGetAccelerationStructureDeviceAddressKHR"));
      Dev->AS.CmdBuild =
          reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
              vkGetDeviceProcAddr(Device,
                                  "vkCmdBuildAccelerationStructuresKHR"));
      if (HasRayTracingPipelineExt) {
        Dev->HasRTPipelineSupport = true;
        Dev->RT.CreatePipelines =
            reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
                vkGetDeviceProcAddr(Device, "vkCreateRayTracingPipelinesKHR"));
        Dev->RT.GetGroupHandles =
            reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(
                vkGetDeviceProcAddr(Device,
                                    "vkGetRayTracingShaderGroupHandlesKHR"));
        Dev->RT.CmdTraceRays = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(
            vkGetDeviceProcAddr(Device, "vkCmdTraceRaysKHR"));

        // Cache SBT handle size / alignments for the lifetime of the device.
        VkPhysicalDeviceProperties2 Props2{};
        Props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        Dev->RTPipelineProps.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
        Props2.pNext = &Dev->RTPipelineProps;
        vkGetPhysicalDeviceProperties2(PhysicalDevice, &Props2);
      }
    }

    return Dev;
  }

  VulkanDevice(std::shared_ptr<VulkanInstance> I, VkPhysicalDevice P,
               VkPhysicalDeviceProperties Props, VkDevice D, VulkanQueue Q,
               llvm::SmallVector<VkLayerProperties, 0> InstanceLayers,
               ExtensionVector DeviceExtensions)
      : Instance(I), PhysicalDevice(P), Props(Props), Device(D),
        GraphicsQueue(std::move(Q)), InstanceLayers(std::move(InstanceLayers)),
        DeviceExtensions(std::move(DeviceExtensions)) {
    const uint64_t DeviceNameSz =
        strnlen(Props.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
    Description = std::string(Props.deviceName, DeviceNameSz);

    FloatControlProp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
    FloatControlProp.pNext = nullptr;

    DriverProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    DriverProps.pNext = &FloatControlProp;

    Props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    Props2.pNext = &DriverProps;
    vkGetPhysicalDeviceProperties2(PhysicalDevice, &Props2);

    const uint64_t DriverNameSz =
        strnlen(DriverProps.driverName, VK_MAX_DRIVER_NAME_SIZE);
    DriverName = std::string(DriverProps.driverName, DriverNameSz);

    const uint64_t DriverInfoSz =
        strnlen(DriverProps.driverInfo, VK_MAX_DRIVER_INFO_SIZE);
    DriverVersion = std::string(DriverProps.driverInfo, DriverInfoSz);

    // 0x8086 is the Vendor ID for Intel
    if (Props.vendorID == 0x8086) {
      FamilyPrefix = static_cast<uint16_t>(Props.deviceID) & 0xFF00;
      const IntelGpuEra Era =
          getIntelGpuEra(static_cast<uint16_t>(Props.deviceID));
      if (Era == IntelGpuEra::Gen7_to_10)
        GPUGeneration = "Intel Gen7-10";
      else if (Era == IntelGpuEra::Gen11_to_14_and_Xe)
        GPUGeneration = "Intel Gen11-14/Xe";
      else
        GPUGeneration = "Intel Unknown";
    } else {
      // We don't have a need yet to identify other GPU vendors.
      GPUGeneration = "Unknown";
    }
#if defined(__APPLE__) && defined(__aarch64__)
    // Apple silicon Macs may have multiple Vulkan drivers sharing one device
    // name. Include the driver name in the description to enable
    // adapter-regex matching.
    Description += " (" + DriverName + ")";
#endif

    CmdBeginDebugUtilsLabel =
        (PFN_vkCmdBeginDebugUtilsLabelEXT)vkGetDeviceProcAddr(
            Device, "vkCmdBeginDebugUtilsLabelEXT");
    CmdEndDebugUtilsLabel = (PFN_vkCmdEndDebugUtilsLabelEXT)vkGetDeviceProcAddr(
        Device, "vkCmdEndDebugUtilsLabelEXT");
    CmdInsertDebugUtilsLabel =
        (PFN_vkCmdInsertDebugUtilsLabelEXT)vkGetDeviceProcAddr(
            Device, "vkCmdInsertDebugUtilsLabelEXT");

    MeshShaderFns = MeshShaderFunctions::create(Device);
  }
  VulkanDevice(const VulkanDevice &) = delete;

  ~VulkanDevice() override {
    if (Device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(Device);
      // Release in-flight command buffers before destroying the device,
      // since their destructors call vkDestroyCommandPool on the VkDevice.
      GraphicsQueue.InFlightBatches.clear();
      // Destroy the queue's fence before the device, since the fence
      // references the VkDevice for vkDestroySemaphore.
      GraphicsQueue.SubmitFence.reset();
      vkDestroyDevice(Device, nullptr);
    }
  }

  llvm::StringRef getAPIName() const override { return "Vulkan"; }
  GPUAPI getAPI() const override { return GPUAPI::Vulkan; }

  static bool classof(const offloadtest::Device *D) {
    return D->getAPI() == GPUAPI::Vulkan;
  }

  Queue &getGraphicsQueue() override { return GraphicsQueue; }

  static VkDescriptorSetLayoutBinding createVkDescriptorSetLayoutBinding(
      uint32_t Binding, VkDescriptorType DescriptorType,
      uint32_t DescriptorCount, VkShaderStageFlags StageFlags) {
    VkDescriptorSetLayoutBinding B = {};
    B.binding = Binding;
    B.descriptorType = DescriptorType;
    B.descriptorCount = DescriptorCount;
    B.stageFlags = StageFlags;
    return B;
  }

  llvm::Error
  createPipelineLayout(const BindingsDesc &BindingsDesc,
                       VkShaderStageFlags StageFlags,
                       llvm::SmallVectorImpl<VkDescriptorSetLayout> &SetLayouts,
                       VkPipelineLayout &PipelineLayout) {
    assert(SetLayouts.empty() && "Output vector SetLayouts must be empty.");

    const DescriptorHeapLayout HeapLayout =
        computeDescriptorHeapLayout(BindingsDesc);

    // Build descriptor set layouts from BindingsDesc.
    for (size_t SetIdx = 0, SetCount = BindingsDesc.DescriptorSetDescs.size();
         SetIdx < SetCount; ++SetIdx) {
      std::vector<VkDescriptorSetLayoutBinding> Binds;
      for (const ResourceBindingDesc &RB :
           BindingsDesc.DescriptorSetDescs[SetIdx].ResourceBindings) {
        // Heap-indexed resources are reached through the heap bindings added
        // below instead of through a binding of their own.
        if (RB.HeapIndex)
          continue;
        const VulkanBinding VKBinding = RB.VKBinding.value();

        VkDescriptorSetLayoutBinding B = createVkDescriptorSetLayoutBinding(
            VKBinding.Binding, getDescriptorType(RB.Kind), RB.DescriptorCount,
            StageFlags);
        Binds.push_back(B);

        if (VKBinding.CounterBinding) {
          VkDescriptorSetLayoutBinding CB = createVkDescriptorSetLayoutBinding(
              *VKBinding.CounterBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              RB.DescriptorCount, StageFlags);
          Binds.push_back(CB);
        }
      }

      // The descriptor heaps always live in set 0. Their entries are sparse,
      // so the unwritten slots are declared as partially bound.
      const bool AddHeaps = (SetIdx == 0) && !HeapLayout.empty();
      llvm::SmallVector<VkDescriptorBindingFlags> BindingFlags;
      size_t ResourceHeapBindIdx = 0;
      if (AddHeaps) {
        // Clear flags for all resources added to Binds so far.
        BindingFlags.assign(Binds.size(), 0u);
        if (HeapLayout.hasResourceHeap()) {
          VkDescriptorSetLayoutBinding B = createVkDescriptorSetLayoutBinding(
              HeapLayout.ResourceHeapBinding,
              HeapLayout.getResourceHeapDescriptorType(),
              HeapLayout.ResourceHeapSize, StageFlags);
          ResourceHeapBindIdx = Binds.size();
          Binds.push_back(B);
          BindingFlags.push_back(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
        }
        if (HeapLayout.hasSamplerHeap()) {
          VkDescriptorSetLayoutBinding B = createVkDescriptorSetLayoutBinding(
              HeapLayout.SamplerHeapBinding, VK_DESCRIPTOR_TYPE_SAMPLER,
              HeapLayout.SamplerHeapSize, StageFlags);
          Binds.push_back(B);
          BindingFlags.push_back(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
        }
        if (HeapLayout.hasCounterHeap()) {
          VkDescriptorSetLayoutBinding B = createVkDescriptorSetLayoutBinding(
              HeapLayout.CounterHeapBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              HeapLayout.CounterHeapSize, StageFlags);
          Binds.push_back(B);
          BindingFlags.push_back(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
        }
      }

      VkDescriptorSetLayoutCreateInfo SetCI = {};
      SetCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
      SetCI.bindingCount = static_cast<uint32_t>(Binds.size());
      SetCI.pBindings = Binds.data();

      llvm::SmallVector<VkMutableDescriptorTypeListEXT, 8> MutableLists;
      VkMutableDescriptorTypeCreateInfoEXT MutableCI = {};
      VkDescriptorSetLayoutBindingFlagsCreateInfo FlagsCI = {};
      if (AddHeaps) {
        if (HeapLayout.needsMutableDescriptorType()) {
          MutableLists.assign(Binds.size(), VkMutableDescriptorTypeListEXT{});
          MutableLists[ResourceHeapBindIdx].descriptorTypeCount =
              static_cast<uint32_t>(HeapLayout.ResourceHeapTypes.size());
          MutableLists[ResourceHeapBindIdx].pDescriptorTypes =
              HeapLayout.ResourceHeapTypes.data();
          MutableCI.sType =
              VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
          MutableCI.mutableDescriptorTypeListCount =
              static_cast<uint32_t>(MutableLists.size());
          MutableCI.pMutableDescriptorTypeLists = MutableLists.data();
          MutableCI.pNext = SetCI.pNext;
          SetCI.pNext = &MutableCI;
        }
        // Add descriptor binding flags.
        FlagsCI.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        FlagsCI.bindingCount = static_cast<uint32_t>(BindingFlags.size());
        FlagsCI.pBindingFlags = BindingFlags.data();
        FlagsCI.pNext = SetCI.pNext;
        SetCI.pNext = &FlagsCI;
      }

      VkDescriptorSetLayout SetLayout = VK_NULL_HANDLE;
      if (auto Err = VK::toError(
              vkCreateDescriptorSetLayout(Device, &SetCI, nullptr, &SetLayout),
              "Failed to create descriptor set layout.")) {
        for (auto *L : SetLayouts)
          vkDestroyDescriptorSetLayout(Device, L, nullptr);
        return Err;
      }
      SetLayouts.push_back(SetLayout);
    }

    llvm::SmallVector<VkPushConstantRange> Ranges;
    for (const auto &PCR : BindingsDesc.PushConstantRanges) {
      const VkPushConstantRange R = {
          static_cast<VkShaderStageFlags>(StageFlags), PCR.OffsetInBytes,
          PCR.SizeInBytes};
      Ranges.emplace_back(std::move(R));
    }

    VkPipelineLayoutCreateInfo LayoutCI = {};
    LayoutCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    LayoutCI.setLayoutCount = static_cast<uint32_t>(SetLayouts.size());
    LayoutCI.pSetLayouts = SetLayouts.empty() ? nullptr : SetLayouts.data();
    LayoutCI.pushConstantRangeCount = static_cast<uint32_t>(Ranges.size());
    LayoutCI.pPushConstantRanges = Ranges.empty() ? nullptr : Ranges.data();
    if (auto Err = VK::toError(
            vkCreatePipelineLayout(Device, &LayoutCI, nullptr, &PipelineLayout),
            "Failed to create pipeline layout.")) {
      for (auto *L : SetLayouts)
        vkDestroyDescriptorSetLayout(Device, L, nullptr);
      return Err;
    }

    return llvm::Error::success();
  }

  llvm::Expected<VkShaderModule>
  createShaderModule(const llvm::MemoryBuffer *Shader, const char *Kind) {
    const llvm::StringRef Bytecode = Shader->getBuffer();
    VkShaderModuleCreateInfo ModuleCI = {};
    ModuleCI.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ModuleCI.codeSize = Bytecode.size();
    ModuleCI.pCode = reinterpret_cast<const uint32_t *>(Bytecode.data());
    VkShaderModule Module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(Device, &ModuleCI, nullptr, &Module))
      return llvm::createStringError(
          std::errc::not_supported, "Failed to create %s shader module.", Kind);
    return Module;
  }

  llvm::Expected<std::unique_ptr<PipelineState>>
  createPipelineCs(llvm::StringRef Name, const BindingsDesc &BindingsDesc,
                   ShaderContainer CS) override {
    const llvm::TimeTraceScope Scope("CreatePipeline", "Vulkan compute");
    auto CSModOrErr = createShaderModule(CS.Shader, "compute");
    if (!CSModOrErr)
      return CSModOrErr.takeError();

    VkShaderModule CSModule = *CSModOrErr;
    // No longer need shader modules after pipeline compilation.
    auto ShaderModuleCleanUp = llvm::scope_exit(
        [&] { vkDestroyShaderModule(Device, CSModule, nullptr); });

    llvm::SmallVector<VkSpecializationMapEntry> SpecEntries;
    llvm::SmallVector<char> SpecData;
    VkSpecializationInfo SpecInfo = {};
    if (auto Err = parseSpecializationConstants(
            CS.SpecializationConstants, SpecEntries, SpecData, SpecInfo))
      return Err;

    llvm::SmallVector<VkDescriptorSetLayout> SetLayouts;
    VkPipelineLayout PipelineLayout = VK_NULL_HANDLE;
    if (auto Err =
            createPipelineLayout(BindingsDesc, VK_SHADER_STAGE_COMPUTE_BIT,
                                 SetLayouts, PipelineLayout))
      return Err;

    auto CleanupState = llvm::scope_exit([&]() {
      for (auto &Layout : SetLayouts)
        vkDestroyDescriptorSetLayout(Device, Layout, nullptr);
    });

    VkPipelineShaderStageCreateInfo StageCI = {};
    StageCI.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    StageCI.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    StageCI.module = CSModule;
    StageCI.pName = CS.EntryPoint.c_str();
    StageCI.pSpecializationInfo =
        CS.SpecializationConstants.empty() ? nullptr : &SpecInfo;

    VkComputePipelineCreateInfo PipelineCI = {};
    PipelineCI.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    PipelineCI.stage = StageCI;
    PipelineCI.layout = PipelineLayout;
    VkPipeline Pipeline = VK_NULL_HANDLE;
    if (auto Err = VK::toError(vkCreateComputePipelines(Device, VK_NULL_HANDLE,
                                                        1, &PipelineCI, nullptr,
                                                        &Pipeline),
                               "Failed to create compute pipeline.")) {
      vkDestroyPipelineLayout(Device, PipelineLayout, nullptr);
      return Err;
    }

    return std::make_unique<VulkanPipelineState>(
        Name, Device, Pipeline, PipelineLayout, std::move(SetLayouts));
  }

  llvm::Expected<VkExtent2D>
  getSupportedFragmentShadingRate(FragmentShadingRate Rate) const {
    const VkExtent2D Requested = getVkFragmentShadingRateExtent(Rate);
    if (Rate == FragmentShadingRate::Rate1x1)
      return Requested;

#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    if (!HasFragmentShadingRateSupport)
      return llvm::createStringError(
          std::errc::not_supported,
          "The Vulkan device does not support pipeline fragment shading "
          "rates.");

    uint32_t RateCount = 0;
    if (auto Err =
            VK::toError(GetPhysicalDeviceFragmentShadingRates(
                            PhysicalDevice, &RateCount, nullptr),
                        "Failed to query Vulkan fragment shading rates."))
      return std::move(Err);

    llvm::SmallVector<VkPhysicalDeviceFragmentShadingRateKHR> Rates(RateCount);
    for (auto &SupportedRate : Rates)
      SupportedRate.sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR;
    if (auto Err =
            VK::toError(GetPhysicalDeviceFragmentShadingRates(
                            PhysicalDevice, &RateCount, Rates.data()),
                        "Failed to query Vulkan fragment shading rates."))
      return std::move(Err);

    for (const auto &SupportedRate : Rates)
      if (SupportedRate.fragmentSize.width == Requested.width &&
          SupportedRate.fragmentSize.height == Requested.height &&
          (SupportedRate.sampleCounts & VK_SAMPLE_COUNT_1_BIT))
        return Requested;

    return llvm::createStringError(
        std::errc::not_supported,
        "The Vulkan device does not support the requested fragment shading "
        "rate for one sample per pixel.");
#else
    return llvm::createStringError(
        std::errc::not_supported,
        "The Vulkan headers do not support VK_KHR_fragment_shading_rate.");
#endif
  }

  llvm::Expected<std::unique_ptr<PipelineState>>
  createTraditionalRasterPipeline(
      llvm::StringRef Name, const BindingsDesc &BindingsDesc,
      const TraditionalRasterPipelineCreateDesc &Desc) override {
    const llvm::TimeTraceScope Scope("CreatePipeline", "Vulkan raster");
    assert(Desc.ViewportCount > 0 &&
           Desc.ViewportCount <= offloadtest::MaxViewports);
    if (auto Err =
            validateVulkanSampleCount(Desc.SampleCount, "Pipeline SampleCount"))
      return Err;

    const ShaderContainer &VS = Desc.VS;
    const ShaderContainer &PS = Desc.PS;
    const std::optional<ShaderContainer> &HS = Desc.HS;
    const std::optional<ShaderContainer> &DS = Desc.DS;
    const std::optional<ShaderContainer> &GS = Desc.GS;
    const llvm::ArrayRef<InputLayoutDesc> InputLayout = Desc.InputLayout;
    const llvm::ArrayRef<Format> RTFormats = Desc.RTFormats;
    const std::optional<Format> DSFormat = Desc.DSFormat;

    VkShaderStageFlags GraphicsFlags = VK_SHADER_STAGE_VERTEX_BIT;
    llvm::SmallVector<VkPipelineShaderStageCreateInfo, 5> ShaderStages;
    // No longer need shader modules after pipeline compilation.
    auto ShaderModuleCleanUp = llvm::scope_exit([&] {
      for (auto &Stage : ShaderStages)
        vkDestroyShaderModule(Device, Stage.module, nullptr);
    });

    llvm::SmallVector<VkSpecializationMapEntry> VSSpecEntries;
    llvm::SmallVector<char> VSSpecData;
    VkSpecializationInfo VSSpecInfo = {};
    {
      if (auto Err = parseSpecializationConstants(VS.SpecializationConstants,
                                                  VSSpecEntries, VSSpecData,
                                                  VSSpecInfo))
        return Err;

      auto VSModOrErr = createShaderModule(VS.Shader, "vertex");
      if (!VSModOrErr)
        return VSModOrErr.takeError();

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
      ShaderStage.module = *VSModOrErr;
      ShaderStage.pName = VS.EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          VS.SpecializationConstants.empty() ? nullptr : &VSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    llvm::SmallVector<VkSpecializationMapEntry> HSSpecEntries;
    llvm::SmallVector<char> HSSpecData;
    VkSpecializationInfo HSSpecInfo = {};
    if (HS) {
      if (auto Err = parseSpecializationConstants(HS->SpecializationConstants,
                                                  HSSpecEntries, HSSpecData,
                                                  HSSpecInfo))
        return Err;

      auto HSModOrErr = createShaderModule(HS->Shader, "hull");
      if (!HSModOrErr)
        return HSModOrErr.takeError();

      GraphicsFlags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
      ShaderStage.module = *HSModOrErr;
      ShaderStage.pName = HS->EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          HS->SpecializationConstants.empty() ? nullptr : &HSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    llvm::SmallVector<VkSpecializationMapEntry> DSSpecEntries;
    llvm::SmallVector<char> DSSpecData;
    VkSpecializationInfo DSSpecInfo = {};
    if (DS) {
      if (auto Err = parseSpecializationConstants(DS->SpecializationConstants,
                                                  DSSpecEntries, DSSpecData,
                                                  DSSpecInfo))
        return Err;

      auto DSModOrErr = createShaderModule(DS->Shader, "domain");
      if (!DSModOrErr)
        return DSModOrErr.takeError();

      GraphicsFlags |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
      ShaderStage.module = *DSModOrErr;
      ShaderStage.pName = DS->EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          DS->SpecializationConstants.empty() ? nullptr : &DSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    llvm::SmallVector<VkSpecializationMapEntry> GSSpecEntries;
    llvm::SmallVector<char> GSSpecData;
    VkSpecializationInfo GSSpecInfo = {};
    if (GS) {
      if (auto Err = parseSpecializationConstants(GS->SpecializationConstants,
                                                  GSSpecEntries, GSSpecData,
                                                  GSSpecInfo))
        return Err;

      auto GSModOrErr = createShaderModule(GS->Shader, "geometry");
      if (!GSModOrErr)
        return GSModOrErr.takeError();

      GraphicsFlags |= VK_SHADER_STAGE_GEOMETRY_BIT;

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
      ShaderStage.module = *GSModOrErr;
      ShaderStage.pName = GS->EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          GS->SpecializationConstants.empty() ? nullptr : &GSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    llvm::SmallVector<VkSpecializationMapEntry> PSSpecEntries;
    llvm::SmallVector<char> PSSpecData;
    VkSpecializationInfo PSSpecInfo = {};
    {
      if (auto Err = parseSpecializationConstants(PS.SpecializationConstants,
                                                  PSSpecEntries, PSSpecData,
                                                  PSSpecInfo))
        return Err;

      auto PSModOrErr = createShaderModule(PS.Shader, "pixel");
      if (!PSModOrErr)
        return PSModOrErr.takeError();

      GraphicsFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      ShaderStage.module = *PSModOrErr;
      ShaderStage.pName = PS.EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          PS.SpecializationConstants.empty() ? nullptr : &PSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    // Build a RenderPassDesc from the PSO's RT/DS formats.
    RenderPassDesc PassDesc;
    PassDesc.SampleCount = Desc.SampleCount;
    PassDesc.ColorAttachments.reserve(RTFormats.size());
    for (const Format F : RTFormats) {
      ColorAttachmentFormatDesc CA = {};
      CA.Fmt = F;
      CA.Load = LoadAction::DontCare;
      CA.Store = StoreAction::DontCare;
      PassDesc.ColorAttachments.push_back(CA);
    }
    if (DSFormat) {
      DepthStencilAttachmentFormatDesc DS = {};
      DS.Fmt = *DSFormat;
      DS.DepthLoad = LoadAction::DontCare;
      DS.DepthStore = StoreAction::DontCare;
      DS.StencilLoad = LoadAction::DontCare;
      DS.StencilStore = StoreAction::DontCare;
      PassDesc.DepthStencil = DS;
    }

    // NOTE: After pipeline creation this render pass can be dropped. Later
    // render passes just need to be compatible with this render pass, or in
    // other words: the format, sample count and number of targets (rt and ds),
    // need to match, but Load/Store ops (and initial/final layout) are ignored.
    auto RenderPassOrErr = createRenderPass(PassDesc);
    if (!RenderPassOrErr)
      return RenderPassOrErr.takeError();
    const std::unique_ptr<offloadtest::RenderPass> RenderPass =
        std::move(*RenderPassOrErr);
    VkRenderPass RenderPassHandle =
        llvm::cast<VulkanRenderPass>(*RenderPass).Handle;

    llvm::SmallVector<VkDescriptorSetLayout> SetLayouts;
    VkPipelineLayout PipelineLayout = VK_NULL_HANDLE;
    if (auto Err = createPipelineLayout(BindingsDesc, GraphicsFlags, SetLayouts,
                                        PipelineLayout))
      return Err;

    // Build vertex input attribute and binding descriptions from InputLayout.
    uint32_t Stride = 0;
    std::vector<VkVertexInputAttributeDescription> Attributes;
    Attributes.reserve(InputLayout.size());
    for (uint32_t I = 0; I < static_cast<uint32_t>(InputLayout.size()); ++I) {
      const InputLayoutDesc &Elem = InputLayout[I];
      assert(!Elem.InstanceStepRate &&
             "Instance step rate is currently not supported.");

      const uint32_t ElemSize = getFormatSizeInBytes(Elem.Fmt);
      VkVertexInputAttributeDescription Attr = {};
      Attr.location = I;
      Attr.binding = 0;
      Attr.format = getVulkanFormat(Elem.Fmt);
      Attr.offset = Elem.OffsetInBytes;
      Attributes.push_back(Attr);
      Stride = std::max(Stride, Elem.OffsetInBytes + ElemSize);
    }

    VkVertexInputBindingDescription BindingDesc = {};
    BindingDesc.binding = 0;
    BindingDesc.stride = Stride;
    BindingDesc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkPipelineVertexInputStateCreateInfo VertexInputCI = {};
    VertexInputCI.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VertexInputCI.vertexBindingDescriptionCount = InputLayout.empty() ? 0 : 1;
    VertexInputCI.pVertexBindingDescriptions =
        InputLayout.empty() ? nullptr : &BindingDesc;
    VertexInputCI.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(Attributes.size());
    VertexInputCI.pVertexAttributeDescriptions =
        Attributes.empty() ? nullptr : Attributes.data();

    VkPipelineInputAssemblyStateCreateInfo InputAssemblyCI = {};
    InputAssemblyCI.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    InputAssemblyCI.topology = getVkPrimitiveTopology(Desc.Topology);

    VkPipelineTessellationStateCreateInfo TessellationCI = {};
    if (Desc.PatchControlPoints) {
      TessellationCI.sType =
          VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
      TessellationCI.patchControlPoints = *Desc.PatchControlPoints;
    }

    VkPipelineViewportStateCreateInfo ViewportCI = {};
    ViewportCI.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    ViewportCI.viewportCount = Desc.ViewportCount;
    ViewportCI.scissorCount = Desc.ViewportCount;

    const VkDynamicState DynStates[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                        VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo DynamicCI = {};
    DynamicCI.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    DynamicCI.dynamicStateCount = 2;
    DynamicCI.pDynamicStates = DynStates;

    VkPipelineRasterizationStateCreateInfo RastCI = {};
    RastCI.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    RastCI.polygonMode = VK_POLYGON_MODE_FILL;
    RastCI.cullMode = VK_CULL_MODE_NONE;
    RastCI.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    RastCI.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo MultisampleCI = {};
    MultisampleCI.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    MultisampleCI.rasterizationSamples = getVulkanSampleCount(Desc.SampleCount);

    VkPipelineDepthStencilStateCreateInfo DepthStencilCI =
        getVKDepthStencilState(Desc.Stencil);

    llvm::SmallVector<VkPipelineColorBlendAttachmentState> BlendAttachments(
        RTFormats.size());
    for (auto &BA : BlendAttachments)
      BA.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo BlendCI = {};
    BlendCI.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    BlendCI.attachmentCount = static_cast<uint32_t>(BlendAttachments.size());
    BlendCI.pAttachments = BlendAttachments.data();

    VkGraphicsPipelineCreateInfo PipelineCI = {};
    PipelineCI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    VkPipelineFragmentShadingRateStateCreateInfoKHR FragmentShadingRateCI{};
    if (Desc.ShadingRate != FragmentShadingRate::Rate1x1) {
      auto FragmentSizeOrErr =
          getSupportedFragmentShadingRate(Desc.ShadingRate);
      if (!FragmentSizeOrErr)
        return FragmentSizeOrErr.takeError();
      FragmentShadingRateCI.sType =
          VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR;
      FragmentShadingRateCI.fragmentSize = *FragmentSizeOrErr;
      FragmentShadingRateCI.combinerOps[0] =
          VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
      FragmentShadingRateCI.combinerOps[1] =
          VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
      PipelineCI.pNext = &FragmentShadingRateCI;
    }
#else
    if (Desc.ShadingRate != FragmentShadingRate::Rate1x1)
      return llvm::createStringError(
          std::errc::not_supported,
          "The Vulkan headers do not support VK_KHR_fragment_shading_rate.");
#endif
    PipelineCI.stageCount = static_cast<uint32_t>(ShaderStages.size());
    PipelineCI.pStages = ShaderStages.data();
    PipelineCI.pVertexInputState = &VertexInputCI;
    PipelineCI.pInputAssemblyState = &InputAssemblyCI;
    PipelineCI.pTessellationState =
        Desc.PatchControlPoints ? &TessellationCI : nullptr;
    PipelineCI.pViewportState = &ViewportCI;
    PipelineCI.pRasterizationState = &RastCI;
    PipelineCI.pMultisampleState = &MultisampleCI;
    PipelineCI.pDepthStencilState = &DepthStencilCI;
    PipelineCI.pColorBlendState = &BlendCI;
    PipelineCI.pDynamicState = &DynamicCI;
    PipelineCI.layout = PipelineLayout;
    PipelineCI.renderPass = RenderPassHandle;

    VkPipeline Pipeline = VK_NULL_HANDLE;
    if (auto Err = VK::toError(vkCreateGraphicsPipelines(Device, VK_NULL_HANDLE,
                                                         1, &PipelineCI,
                                                         nullptr, &Pipeline),
                               "Failed to create graphics pipeline.")) {
      vkDestroyPipelineLayout(Device, PipelineLayout, nullptr);
      for (auto *L : SetLayouts)
        vkDestroyDescriptorSetLayout(Device, L, nullptr);
      return Err;
    }

    return std::make_unique<VulkanPipelineState>(
        Name, Device, Pipeline, PipelineLayout, std::move(SetLayouts));
  }

  llvm::Expected<std::unique_ptr<PipelineState>> createMeshShaderRasterPipeline(
      llvm::StringRef Name, const BindingsDesc &BindingsDesc,
      const MeshShaderRasterPipelineCreateDesc &Desc) override {
    const llvm::TimeTraceScope Scope("CreatePipeline", "Vulkan mesh");
    if (auto Err =
            validateVulkanSampleCount(Desc.SampleCount, "Pipeline SampleCount"))
      return Err;

    assert(Desc.RTFormats.size() <= 8);
    assert(Desc.ViewportCount > 0 &&
           Desc.ViewportCount <= offloadtest::MaxViewports);

    VkShaderStageFlags GraphicsFlags = VK_SHADER_STAGE_MESH_BIT_EXT;
    llvm::SmallVector<VkPipelineShaderStageCreateInfo, 3> ShaderStages;
    // No longer need shader modules after pipeline compilation.
    auto ShaderModuleCleanUp = llvm::scope_exit([&] {
      for (auto &Stage : ShaderStages)
        vkDestroyShaderModule(Device, Stage.module, nullptr);
    });

    llvm::SmallVector<VkSpecializationMapEntry> MSSpecEntries;
    llvm::SmallVector<char> MSSpecData;
    VkSpecializationInfo MSSpecInfo = {};
    {
      if (auto Err = parseSpecializationConstants(
              Desc.MS.SpecializationConstants, MSSpecEntries, MSSpecData,
              MSSpecInfo))
        return Err;

      auto MSModOrErr = createShaderModule(Desc.MS.Shader, "mesh");
      if (!MSModOrErr)
        return MSModOrErr.takeError();

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_MESH_BIT_EXT;
      ShaderStage.module = *MSModOrErr;
      ShaderStage.pName = Desc.MS.EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          Desc.MS.SpecializationConstants.empty() ? nullptr : &MSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    llvm::SmallVector<VkSpecializationMapEntry> ASSpecEntries;
    llvm::SmallVector<char> ASSpecData;
    VkSpecializationInfo ASSpecInfo = {};
    if (Desc.AS) {
      if (auto Err = parseSpecializationConstants(
              (*Desc.AS).SpecializationConstants, ASSpecEntries, ASSpecData,
              ASSpecInfo))
        return Err;

      auto ASModOrErr = createShaderModule((*Desc.AS).Shader, "task");
      if (!ASModOrErr)
        return ASModOrErr.takeError();

      GraphicsFlags |= VK_SHADER_STAGE_TASK_BIT_EXT;

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_TASK_BIT_EXT;
      ShaderStage.module = *ASModOrErr;
      ShaderStage.pName = (*Desc.AS).EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          (*Desc.AS).SpecializationConstants.empty() ? nullptr : &ASSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    llvm::SmallVector<VkSpecializationMapEntry> PSSpecEntries;
    llvm::SmallVector<char> PSSpecData;
    VkSpecializationInfo PSSpecInfo = {};
    if (Desc.PS) {
      if (auto Err = parseSpecializationConstants(
              (*Desc.PS).SpecializationConstants, PSSpecEntries, PSSpecData,
              PSSpecInfo))
        return Err;

      auto PSModOrErr = createShaderModule((*Desc.PS).Shader, "pixel");
      if (!PSModOrErr)
        return PSModOrErr.takeError();

      GraphicsFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;

      VkPipelineShaderStageCreateInfo ShaderStage = {};
      ShaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      ShaderStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      ShaderStage.module = *PSModOrErr;
      ShaderStage.pName = (*Desc.PS).EntryPoint.c_str();
      ShaderStage.pSpecializationInfo =
          (*Desc.PS).SpecializationConstants.empty() ? nullptr : &PSSpecInfo;
      ShaderStages.push_back(ShaderStage);
    }

    // Build a RenderPassDesc from the PSO's RT/DS formats.
    RenderPassDesc PassDesc;
    PassDesc.SampleCount = Desc.SampleCount;
    PassDesc.ColorAttachments.reserve(Desc.RTFormats.size());
    for (const Format F : Desc.RTFormats) {
      ColorAttachmentFormatDesc CA = {};
      CA.Fmt = F;
      PassDesc.ColorAttachments.push_back(CA);
    }
    if (Desc.DSFormat) {
      DepthStencilAttachmentFormatDesc DS = {};
      DS.Fmt = *Desc.DSFormat;
      PassDesc.DepthStencil = DS;
    }

    // NOTE: After pipeline creation this render pass can be dropped. Later
    // render passes just need to be compatible with this render pass, or in
    // other words: the format, sample count and number of targets (rt and ds),
    // need to match.
    auto RenderPassOrErr = createRenderPass(PassDesc);
    if (!RenderPassOrErr)
      return RenderPassOrErr.takeError();
    const std::unique_ptr<offloadtest::RenderPass> RenderPass =
        std::move(*RenderPassOrErr);
    VkRenderPass RenderPassHandle =
        llvm::cast<VulkanRenderPass>(*RenderPass).Handle;

    llvm::SmallVector<VkDescriptorSetLayout> SetLayouts;
    VkPipelineLayout PipelineLayout = VK_NULL_HANDLE;
    if (auto Err = createPipelineLayout(BindingsDesc, GraphicsFlags, SetLayouts,
                                        PipelineLayout))
      return Err;

    VkPipelineViewportStateCreateInfo ViewportCI = {};
    ViewportCI.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    ViewportCI.viewportCount = Desc.ViewportCount;
    ViewportCI.scissorCount = Desc.ViewportCount;

    const VkDynamicState DynStates[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                        VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo DynamicCI = {};
    DynamicCI.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    DynamicCI.dynamicStateCount = 2;
    DynamicCI.pDynamicStates = DynStates;

    VkPipelineRasterizationStateCreateInfo RastCI = {};
    RastCI.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    RastCI.polygonMode = VK_POLYGON_MODE_FILL;
    RastCI.cullMode = VK_CULL_MODE_NONE;
    RastCI.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    RastCI.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo MultisampleCI = {};
    MultisampleCI.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    MultisampleCI.rasterizationSamples = getVulkanSampleCount(Desc.SampleCount);

    VkPipelineDepthStencilStateCreateInfo DepthStencilCI =
        getVKDepthStencilState(Desc.Stencil);

    llvm::SmallVector<VkPipelineColorBlendAttachmentState> BlendAttachments(
        Desc.RTFormats.size());
    for (auto &BA : BlendAttachments)
      BA.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo BlendCI = {};
    BlendCI.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    BlendCI.attachmentCount = static_cast<uint32_t>(BlendAttachments.size());
    BlendCI.pAttachments = BlendAttachments.data();

    VkGraphicsPipelineCreateInfo PipelineCI = {};
    PipelineCI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    VkPipelineFragmentShadingRateStateCreateInfoKHR FragmentShadingRateCI{};
    if (Desc.ShadingRate != FragmentShadingRate::Rate1x1) {
      auto FragmentSizeOrErr =
          getSupportedFragmentShadingRate(Desc.ShadingRate);
      if (!FragmentSizeOrErr)
        return FragmentSizeOrErr.takeError();
      FragmentShadingRateCI.sType =
          VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR;
      FragmentShadingRateCI.fragmentSize = *FragmentSizeOrErr;
      FragmentShadingRateCI.combinerOps[0] =
          VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
      FragmentShadingRateCI.combinerOps[1] =
          VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
      PipelineCI.pNext = &FragmentShadingRateCI;
    }
#else
    if (Desc.ShadingRate != FragmentShadingRate::Rate1x1)
      return llvm::createStringError(
          std::errc::not_supported,
          "The Vulkan headers do not support VK_KHR_fragment_shading_rate.");
#endif
    PipelineCI.stageCount = static_cast<uint32_t>(ShaderStages.size());
    PipelineCI.pStages = ShaderStages.data();
    PipelineCI.pViewportState = &ViewportCI;
    PipelineCI.pRasterizationState = &RastCI;
    PipelineCI.pMultisampleState = &MultisampleCI;
    PipelineCI.pDepthStencilState = &DepthStencilCI;
    PipelineCI.pColorBlendState = &BlendCI;
    PipelineCI.pDynamicState = &DynamicCI;
    PipelineCI.layout = PipelineLayout;
    PipelineCI.renderPass = RenderPassHandle;

    VkPipeline Pipeline = VK_NULL_HANDLE;
    if (auto Err = VK::toError(vkCreateGraphicsPipelines(Device, VK_NULL_HANDLE,
                                                         1, &PipelineCI,
                                                         nullptr, &Pipeline),
                               "Failed to create mesh shader pipeline.")) {
      vkDestroyPipelineLayout(Device, PipelineLayout, nullptr);
      for (auto *L : SetLayouts)
        vkDestroyDescriptorSetLayout(Device, L, nullptr);
      return Err;
    }

    return std::make_unique<VulkanPipelineState>(
        Name, Device, Pipeline, PipelineLayout, std::move(SetLayouts));
  }

  // Defined out-of-line below — needs VKRayTracingPipelineState's full type
  // and the device-loaded ray-tracing pipeline entry points.
  llvm::Expected<std::unique_ptr<PipelineState>>
  createPipelineRT(llvm::StringRef Name, const BindingsDesc &BndDesc,
                   const RayTracingPipelineCreateDesc &Desc) override;

  llvm::Expected<std::unique_ptr<ShaderBindingTable>>
  createShaderBindingTable(const PipelineState &PSO,
                           const ShaderBindingTableDesc &Desc) override;

  llvm::Expected<std::unique_ptr<offloadtest::Fence>>
  createFence(llvm::StringRef Name) override {
    return VulkanFence::create(Device, Name);
  }

  llvm::Expected<std::unique_ptr<offloadtest::MemoryHeap>>
  createMemoryHeap(std::string /*Name*/, size_t /*SizeInBytes*/) override {
    return llvm::createStringError(
        std::errc::not_supported,
        "Vulkan backend does not yet support memory heaps.");
  }

  llvm::Expected<std::unique_ptr<offloadtest::Buffer>>
  createBuffer(std::string Name, const BufferCreateDesc &Desc,
               size_t SizeInBytes) override {
    VkBufferCreateInfo BufInfo = {};
    BufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    BufInfo.size = SizeInBytes;
    BufInfo.usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    BufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    switch (Desc.Usage) {
    case BufferUsage::Storage:
      BufInfo.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      break;
    case BufferUsage::ConstantBuffer:
      BufInfo.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      break;
    case BufferUsage::IndexBuffer:
      BufInfo.usage |=
          VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      break;
    case BufferUsage::VertexBuffer:
      BufInfo.usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      break;
    case BufferUsage::IndirectArgs:
      BufInfo.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      break;
    }

    // When ray tracing is supported, every buffer is eligible to act as an
    // acceleration-structure build input and to expose a device address. The
    // shared AS build helper assumes Storage buffers carry these flags.
    if (HasASSupport)
      BufInfo.usage |=
          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

    VkBuffer BufferObject;
    if (auto Err = VK::toError(
            vkCreateBuffer(Device, &BufInfo, nullptr, &BufferObject),
            "Failed to create device buffer."))
      return Err;

    VkMemoryRequirements MemReqs;
    vkGetBufferMemoryRequirements(Device, BufferObject, &MemReqs);

    VkMemoryAllocateFlagsInfo AllocFlagsInfo = {};
    AllocFlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    AllocFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo AllocInfo = {};
    AllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    if (HasASSupport)
      AllocInfo.pNext = &AllocFlagsInfo;
    AllocInfo.allocationSize = MemReqs.size;
    auto MemIdx = getMemoryIndex(PhysicalDevice, MemReqs.memoryTypeBits,
                                 getVulkanMemoryFlags(Desc.Location));
    if (!MemIdx) {
      vkDestroyBuffer(Device, BufferObject, nullptr);
      return MemIdx.takeError();
    }
    AllocInfo.memoryTypeIndex = *MemIdx;

    VkBuffer CounterBuffer = nullptr;
    VkMemoryRequirements CounterMemReqs = {};
    VkDeviceSize CounterOffsetInBytes = 0;
    if (Desc.HasCounter) {
      VkBuffer CounterBuffer;
      VkBufferCreateInfo CounterBufferInfo = {};
      CounterBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      CounterBufferInfo.size = sizeof(uint32_t);
      CounterBufferInfo.usage = BufInfo.usage;
      CounterBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (auto Err = VK::toError(vkCreateBuffer(Device, &CounterBufferInfo,
                                                nullptr, &CounterBuffer),
                                 "Could not create counter buffer.")) {
        vkDestroyBuffer(Device, BufferObject, nullptr);
        return Err;
      }

      vkGetBufferMemoryRequirements(Device, CounterBuffer, &CounterMemReqs);

      CounterOffsetInBytes =
          llvm::alignTo(AllocInfo.allocationSize, CounterMemReqs.alignment);
      AllocInfo.allocationSize = CounterOffsetInBytes + CounterMemReqs.size;

      assert(MemReqs.memoryTypeBits == CounterMemReqs.memoryTypeBits &&
             "We are expecting the main resource and counter resource to have "
             "the same memory type.");
    }

    VkDeviceMemory DeviceMemory;
    if (auto Err = VK::toError(
            vkAllocateMemory(Device, &AllocInfo, nullptr, &DeviceMemory),
            "Failed to allocate device memory.")) {
      if (CounterBuffer)
        vkDestroyBuffer(Device, CounterBuffer, nullptr);
      vkDestroyBuffer(Device, BufferObject, nullptr);
      return Err;
    }

    if (auto Err = VK::toError(
            vkBindBufferMemory(Device, BufferObject, DeviceMemory, 0),
            "Failed to bind device buffer memory.")) {
      if (CounterBuffer)
        vkDestroyBuffer(Device, CounterBuffer, nullptr);
      vkDestroyBuffer(Device, BufferObject, nullptr);
      vkFreeMemory(Device, DeviceMemory, nullptr);
      return Err;
    }

    if (CounterBuffer != nullptr) {
      if (auto Err = VK::toError(vkBindBufferMemory(Device, CounterBuffer,
                                                    DeviceMemory,
                                                    CounterOffsetInBytes),
                                 "Failed to bind counter buffer memory.")) {
        if (CounterBuffer)
          vkDestroyBuffer(Device, CounterBuffer, nullptr);
        vkDestroyBuffer(Device, BufferObject, nullptr);
        vkFreeMemory(Device, DeviceMemory, nullptr);
        return Err;
      }
    }

    VkDeviceAddress DevAddr = 0;
    if (HasASSupport) {
      VkBufferDeviceAddressInfo AddrInfo = {};
      AddrInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
      AddrInfo.buffer = BufferObject;
      DevAddr = vkGetBufferDeviceAddress(Device, &AddrInfo);
    }

    return std::make_unique<VulkanBuffer>(Device, BufferObject, CounterBuffer,
                                          DeviceMemory, DevAddr, Name, Desc,
                                          SizeInBytes);
  }

  // Framebuffer limits are format-independent; intersect them with the
  // per-format image properties.
  llvm::Error validateSampleCountSupport(const TextureCreateDesc &Desc,
                                         const VkImageCreateInfo &ImageInfo) {
    if (Desc.SampleCount == 1)
      return llvm::Error::success();

    VkImageFormatProperties FmtProps = {};
    if (auto Err = VK::toError(
            vkGetPhysicalDeviceImageFormatProperties(
                PhysicalDevice, ImageInfo.format, ImageInfo.imageType,
                ImageInfo.tiling, ImageInfo.usage, ImageInfo.flags, &FmtProps),
            "Format is not supported for the requested image usage."))
      return Err;

    VkSampleCountFlags Supported = FmtProps.sampleCounts;
    if (isDepthFormat(Desc.Fmt)) {
      Supported &= Props.limits.framebufferDepthSampleCounts;
      if (isStencilFormat(Desc.Fmt))
        Supported &= Props.limits.framebufferStencilSampleCounts;
    } else {
      Supported &= Props.limits.framebufferColorSampleCounts;
    }
    const VkSampleCountFlagBits Wanted = getVulkanSampleCount(Desc.SampleCount);
    if ((Supported & Wanted) == 0)
      return llvm::createStringError(
          std::errc::not_supported,
          "SampleCount %u is not supported for format '%s' on this device "
          "(supported mask 0x%x).",
          Desc.SampleCount, getFormatName(Desc.Fmt).data(),
          static_cast<unsigned>(Supported));

    return llvm::Error::success();
  }

  llvm::Expected<std::unique_ptr<offloadtest::Texture>>
  createTexture(std::string Name, const TextureCreateDesc &Desc) override {
    if (auto Err = validateTextureCreateDesc(Desc))
      return Err;
    if (auto Err = validateVulkanSampleCount(Desc.SampleCount, "SampleCount"))
      return Err;
    if (Desc.Backing == MemoryBacking::Sparse)
      return llvm::createStringError(
          std::errc::not_supported,
          "Vulkan backend does not yet support sparse texture backing.");

    VkImageCreateInfo ImageInfo = {};
    ImageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ImageInfo.imageType = VK_IMAGE_TYPE_2D;
    ImageInfo.format = getVulkanFormat(Desc.Fmt);
    ImageInfo.extent = {Desc.Width, Desc.Height, 1};
    ImageInfo.mipLevels = Desc.MipLevels;
    ImageInfo.arrayLayers = Desc.ArraySlices;
    ImageInfo.samples = getVulkanSampleCount(Desc.SampleCount);
    ImageInfo.tiling = Desc.Location == MemoryLocation::GpuOnly
                           ? VK_IMAGE_TILING_OPTIMAL
                           : VK_IMAGE_TILING_LINEAR;
    ImageInfo.usage = getVulkanImageUsage(Desc.Usage);
    ImageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ImageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (auto Err = validateSampleCountSupport(Desc, ImageInfo))
      return Err;

    VkImage Image;
    if (auto Err =
            VK::toError(vkCreateImage(Device, &ImageInfo, nullptr, &Image),
                        "Failed to create image."))
      return Err;

    VkMemoryRequirements MemReqs;
    vkGetImageMemoryRequirements(Device, Image, &MemReqs);

    VkMemoryAllocateInfo AllocInfo = {};
    AllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    AllocInfo.allocationSize = MemReqs.size;
    auto MemIdx = getMemoryIndex(PhysicalDevice, MemReqs.memoryTypeBits,
                                 getVulkanMemoryFlags(Desc.Location));
    if (!MemIdx) {
      vkDestroyImage(Device, Image, nullptr);
      return MemIdx.takeError();
    }
    AllocInfo.memoryTypeIndex = *MemIdx;

    VkDeviceMemory DeviceMemory;
    if (auto Err = VK::toError(
            vkAllocateMemory(Device, &AllocInfo, nullptr, &DeviceMemory),
            "Failed to allocate image memory.")) {
      vkDestroyImage(Device, Image, nullptr);
      return Err;
    }
    if (auto Err =
            VK::toError(vkBindImageMemory(Device, Image, DeviceMemory, 0),
                        "Failed to bind image memory.")) {
      vkDestroyImage(Device, Image, nullptr);
      vkFreeMemory(Device, DeviceMemory, nullptr);
      return Err;
    }

    VkImageAspectFlags FullAspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    if (isDepthFormat(Desc.Fmt)) {
      FullAspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
      if (isStencilFormat(Desc.Fmt))
        FullAspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    const VkImageSubresourceRange FullRange{
        /*aspectMask=*/FullAspectMask,
        /*baseMipLevel=*/0,
        /*levelCount=*/Desc.MipLevels,
        /*baseArrayLayer=*/0,
        /*layerCount=*/Desc.ArraySlices,
    };

    VkImageLayout PreferredLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if ((Desc.Usage & TextureUsage::Storage))
      PreferredLayout = VK_IMAGE_LAYOUT_GENERAL;

    auto Tex = std::make_unique<VulkanTexture>(
        Device, Image, DeviceMemory, Name, Desc, PreferredLayout, FullRange,
        ImageInfo.tiling, MemReqs.size);

    const bool IsRT = (Desc.Usage & TextureUsage::RenderTarget) != 0;
    const bool IsDS = (Desc.Usage & TextureUsage::DepthStencil) != 0;
    if (IsRT || IsDS) {
      VkImageViewCreateInfo ViewCi = {};
      ViewCi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      ViewCi.viewType = VK_IMAGE_VIEW_TYPE_2D;
      ViewCi.format = getVulkanFormat(Desc.Fmt);
      ViewCi.subresourceRange.baseMipLevel = 0;
      ViewCi.subresourceRange.levelCount = 1;
      ViewCi.subresourceRange.baseArrayLayer = 0;
      ViewCi.subresourceRange.layerCount = 1;
      ViewCi.image = Image;
      if (IsRT) {
        ViewCi.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                             VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
        ViewCi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      } else {
        ViewCi.subresourceRange.aspectMask =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      }
      // Tex destructor will clean up Image + Memory on failure.
      if (auto Err = VK::toError(
              vkCreateImageView(Device, &ViewCi, nullptr, &Tex->View),
              "Failed to create image view."))
        return Err;
    }

    return Tex;
  }

  llvm::Expected<std::unique_ptr<Sampler>>
  createSampler(std::string, const SamplerCreateDesc &) override {
    return llvm::createStringError("createSampler is unimplemented on Vulkan.");
  }

  uint32_t getTextureUploadRowStrideInBytes(
      const TextureCreateDesc &Desc) const override {
    const uint64_t TightRow =
        uint64_t(Desc.Width) * getFormatSizeInBytes(Desc.Fmt);
    return static_cast<uint32_t>(llvm::alignTo(
        TightRow, Props.limits.optimalBufferCopyRowPitchAlignment));
  }

  TextureUploadLayout
  getTextureUploadLayout(const TextureCreateDesc &Desc) const override {
    // copyBufferToTexture consumes a tightly-packed staging buffer.
    return computeTightTextureUploadLayout(Desc);
  }

  const Capabilities &getCapabilities() override {
    if (Caps.empty())
      queryCapabilities();
    return Caps;
  }

  void printExtra(llvm::raw_ostream &OS) override {
    OS << "  Layers:\n";
    for (auto &Layer : InstanceLayers) {
      uint64_t Sz = strnlen(Layer.layerName, VK_MAX_EXTENSION_NAME_SIZE);
      OS << "  - LayerName: " << llvm::StringRef(Layer.layerName, Sz) << "\n";
      OS << "    SpecVersion: " << Layer.specVersion << "\n";
      OS << "    ImplVersion: " << Layer.implementationVersion << "\n";
      Sz = strnlen(Layer.description, VK_MAX_DESCRIPTION_SIZE);
      OS << "    LayerDesc: " << llvm::StringRef(Layer.description, Sz) << "\n";
    }

    OS << "  Extensions:\n";
    for (const auto &Ext : DeviceExtensions) {
      OS << "  - ExtensionName: " << llvm::StringRef(Ext.extensionName) << "\n";
      OS << "    SpecVersion: " << Ext.specVersion << "\n";
    }
  }

  const VkPhysicalDeviceProperties &getProps() const { return Props; }

private:
  void queryCapabilities() {
    const bool HasVulkan12 =
        Props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0);
    const bool HasVulkan13 =
        Props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0);
#ifdef VK_VERSION_1_4
    const bool HasVulkan14 =
        Props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 4, 0);
#endif

    VkPhysicalDeviceFeatures2 Features{};
    Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan11Features Features11{};
    Features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features Features12{};
    Features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features Features13{};
    Features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
#ifdef VK_VERSION_1_4
    VkPhysicalDeviceVulkan14Features Features14{};
    Features14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
#endif
#ifdef VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT
        FeaturesImageAtomicInt64{};
    FeaturesImageAtomicInt64.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;
    const bool HasShaderImageAtomicInt64Ext = isExtensionSupported(
        DeviceExtensions, VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
#endif
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT FeaturesAtomicFloat{};
    FeaturesAtomicFloat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    const bool HasShaderAtomicFloatExt = isExtensionSupported(
        DeviceExtensions, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
#ifdef VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR
        FeaturesFragmentShaderBarycentric{};
    FeaturesFragmentShaderBarycentric.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
    const bool HasFragmentShaderBarycentricExt = isExtensionSupported(
        DeviceExtensions, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
#endif

#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR
        FeaturesFragmentShadingRate{};
    FeaturesFragmentShadingRate.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
    const bool HasFragmentShadingRateExt = isExtensionSupported(
        DeviceExtensions, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
#endif

    Features.pNext = &Features11;
    if (HasVulkan12)
      Features11.pNext = &Features12;
    if (HasVulkan13)
      Features12.pNext = &Features13;
#ifdef VK_VERSION_1_4
    if (HasVulkan14)
      Features13.pNext = &Features14;
#endif
#ifdef VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME
    // Append the VK_EXT_shader_image_atomic_int64 features struct to the
    // pNext chain, but only if the device advertises the extension --
    // otherwise drivers may reject the unknown sType. The chain above is
    // built version-by-version (11 -> 12 -> 13 -> 14), so the correct
    // attachment point is whichever Features1X struct is currently the
    // tail for this device's apiVersion.
    if (HasShaderImageAtomicInt64Ext) {
#ifdef VK_VERSION_1_4
      if (HasVulkan14)
        Features14.pNext = &FeaturesImageAtomicInt64;
      else
#endif
          if (HasVulkan13)
        Features13.pNext = &FeaturesImageAtomicInt64;
      else if (HasVulkan12)
        Features12.pNext = &FeaturesImageAtomicInt64;
      else
        Features11.pNext = &FeaturesImageAtomicInt64;
    }
#endif
    // pNext order is irrelevant, so splice in at the head.
    if (HasShaderAtomicFloatExt) {
      FeaturesAtomicFloat.pNext = Features.pNext;
      Features.pNext = &FeaturesAtomicFloat;
    }
#ifdef VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME
    if (HasFragmentShaderBarycentricExt) {
      FeaturesFragmentShaderBarycentric.pNext = Features.pNext;
      Features.pNext = &FeaturesFragmentShaderBarycentric;
    }
#endif
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
    if (HasFragmentShadingRateExt) {
      FeaturesFragmentShadingRate.pNext = Features.pNext;
      Features.pNext = &FeaturesFragmentShadingRate;
    }
#endif
    vkGetPhysicalDeviceFeatures2(PhysicalDevice, &Features);

    Caps.insert(std::make_pair(
        "APIMajorVersion",
        makeCapability<uint32_t>("APIMajorVersion",
                                 VK_API_VERSION_MAJOR(Props.apiVersion))));

    Caps.insert(std::make_pair(
        "APIMinorVersion",
        makeCapability<uint32_t>("APIMinorVersion",
                                 VK_API_VERSION_MINOR(Props.apiVersion))));

    VulkanQuadFeatures QuadFeatures(PhysicalDevice, DeviceExtensions);
#define VULKAN_QUAD_FEATURE_BOOL(Name, Field)                                  \
  Caps.insert(std::make_pair(                                                  \
      #Name, makeCapability<bool>(#Name, QuadFeatures.Field.Name)));
    const auto SupportsSampledImage = [this](VkFormat Format) {
      VkFormatProperties FormatProps;
      vkGetPhysicalDeviceFormatProperties(PhysicalDevice, Format, &FormatProps);
      return (FormatProps.optimalTilingFeatures &
              VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    };
    Caps.insert(std::make_pair(
        "R64UintSampledImage",
        makeCapability<bool>("R64UintSampledImage",
                             SupportsSampledImage(VK_FORMAT_R64_UINT))));
    Caps.insert(std::make_pair(
        "R64SintSampledImage",
        makeCapability<bool>("R64SintSampledImage",
                             SupportsSampledImage(VK_FORMAT_R64_SINT))));

#define VULKAN_FLOAT_CONTROLS_FEATURE_BOOL(Name)                               \
  Caps.insert(std::make_pair(                                                  \
      #Name, makeCapability<bool>(#Name, FloatControlProp.Name)));
#define VULKAN_FEATURE_BOOL(Name)                                              \
  Caps.insert(std::make_pair(                                                  \
      #Name, makeCapability<bool>(#Name, Features.features.Name)));
#define VULKAN11_FEATURE_BOOL(Name)                                            \
  Caps.insert(                                                                 \
      std::make_pair(#Name, makeCapability<bool>(#Name, Features11.Name)));
#define VULKAN12_FEATURE_BOOL(Name)                                            \
  Caps.insert(                                                                 \
      std::make_pair(#Name, makeCapability<bool>(#Name, Features12.Name)));
#define VULKAN13_FEATURE_BOOL(Name)                                            \
  Caps.insert(                                                                 \
      std::make_pair(#Name, makeCapability<bool>(#Name, Features13.Name)));
#ifdef VK_VERSION_1_4
#define VULKAN14_FEATURE_BOOL(Name)                                            \
  Caps.insert(                                                                 \
      std::make_pair(#Name, makeCapability<bool>(#Name, Features14.Name)));
#endif
#ifdef VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME
#define VULKAN_EXT_SHADER_IMAGE_ATOMIC_INT64_FEATURE_BOOL(Name)                \
  Caps.insert(std::make_pair(                                                  \
      #Name, makeCapability<bool>(#Name, HasShaderImageAtomicInt64Ext &&       \
                                             FeaturesImageAtomicInt64.Name)));
#endif
#define VULKAN_EXT_SHADER_ATOMIC_FLOAT_FEATURE_BOOL(Name)                      \
  Caps.insert(std::make_pair(                                                  \
      #Name, makeCapability<bool>(#Name, HasShaderAtomicFloatExt &&            \
                                             FeaturesAtomicFloat.Name)));
#ifdef VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME
#define VULKAN_KHR_FRAGMENT_SHADER_BARYCENTRIC_FEATURE_BOOL(Name)              \
  Caps.insert(std::make_pair(                                                  \
      #Name, makeCapability<bool>(                                             \
                 #Name, HasFragmentShaderBarycentricExt &&                     \
                            FeaturesFragmentShaderBarycentric.Name)));
#endif
#ifdef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
#define VULKAN_KHR_FRAGMENT_SHADING_RATE_FEATURE_BOOL(Name)                    \
  Caps.insert(std::make_pair(                                                  \
      #Name,                                                                   \
      makeCapability<bool>(#Name, HasFragmentShadingRateExt &&                 \
                                      FeaturesFragmentShadingRate.Name)));
#endif
#include "VKFeatures.def"
  }

public:
  llvm::Expected<std::unique_ptr<offloadtest::CommandBuffer>>
  createCommandBuffer() override {
    auto CBOrErr = VulkanCommandBuffer::create(
        Device, GraphicsQueue.QueueFamilyIdx, CmdBeginDebugUtilsLabel,
        CmdEndDebugUtilsLabel, CmdInsertDebugUtilsLabel, MeshShaderFns);
    if (!CBOrErr)
      return CBOrErr.takeError();
    (*CBOrErr)->Dev = this;
    return std::unique_ptr<offloadtest::CommandBuffer>(std::move(*CBOrErr));
  }

  llvm::Expected<std::unique_ptr<offloadtest::RenderPass>>
  createRenderPass(const offloadtest::RenderPassDesc &Desc) override {
    if (auto Err = validateVulkanSampleCount(Desc.SampleCount,
                                             "RenderPassDesc.SampleCount"))
      return Err;

    llvm::SmallVector<VkAttachmentDescription, 9> Attachments;
    llvm::SmallVector<VkAttachmentReference, 8> ColorRefs;

    for (const ColorAttachmentFormatDesc &Color : Desc.ColorAttachments) {
      VkAttachmentDescription AD = {};
      AD.format = getVulkanFormat(Color.Fmt);
      AD.samples = getVulkanSampleCount(Desc.SampleCount);
      AD.loadOp = getVkLoadOp(Color.Load);
      AD.storeOp = getVkStoreOp(Color.Store);
      AD.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      AD.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      // If we are loading, the layout MUST be defined and in color attachment
      // optimal state.
      // If we are NOT loading (clearing or don't care), we are discarding the
      // original contents of the texture, and use an undefined layout. This
      // allows us to receive a texture in _any_ layout including uninitialized
      // textures.
      AD.initialLayout = Color.Load == LoadAction::Load
                             ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                             : VK_IMAGE_LAYOUT_UNDEFINED;
      AD.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

      VkAttachmentReference Ref = {};
      Ref.attachment = static_cast<uint32_t>(Attachments.size());
      Ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

      Attachments.push_back(AD);
      ColorRefs.push_back(Ref);
    }

    VkAttachmentReference DepthReference = {};
    if (Desc.DepthStencil) {
      const auto &DS = *Desc.DepthStencil;
      VkAttachmentDescription AD = {};
      AD.format = getVulkanFormat(DS.Fmt);
      AD.samples = getVulkanSampleCount(Desc.SampleCount);
      AD.loadOp = getVkLoadOp(DS.DepthLoad);
      AD.storeOp = getVkStoreOp(DS.DepthStore);
      AD.stencilLoadOp = getVkLoadOp(DS.StencilLoad);
      AD.stencilStoreOp = getVkStoreOp(DS.StencilStore);
      AD.initialLayout = (DS.DepthLoad == LoadAction::Load ||
                          DS.StencilLoad == LoadAction::Load)
                             ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                             : VK_IMAGE_LAYOUT_UNDEFINED;
      AD.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

      DepthReference.attachment = static_cast<uint32_t>(Attachments.size());
      DepthReference.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

      Attachments.push_back(AD);
    }

    VkSubpassDescription Subpass = {};
    Subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    Subpass.colorAttachmentCount = static_cast<uint32_t>(ColorRefs.size());
    Subpass.pColorAttachments = ColorRefs.data();
    Subpass.pDepthStencilAttachment =
        Desc.DepthStencil ? &DepthReference : nullptr;

    VkRenderPassCreateInfo RPCI = {};
    RPCI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    RPCI.attachmentCount = static_cast<uint32_t>(Attachments.size());
    RPCI.pAttachments = Attachments.data();
    RPCI.subpassCount = 1;
    RPCI.pSubpasses = &Subpass;

    VkRenderPass Handle = VK_NULL_HANDLE;
    if (auto Err =
            VK::toError(vkCreateRenderPass(Device, &RPCI, nullptr, &Handle),
                        "Failed to create render pass."))
      return Err;
    return std::make_unique<VulkanRenderPass>(Device, Handle, Desc);
  }

  // Helper: create a buffer with device address support.
  llvm::Expected<BufferRef>
  createBufferWithDeviceAddress(VkDeviceSize Size,
                                VkBufferUsageFlags ExtraUsage) {
    return createBuffer(ExtraUsage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, Size, nullptr,
                        VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT);
  }

  llvm::Expected<AccelerationStructureSizes>
  getBLASBuildSizes(llvm::ArrayRef<TriangleGeometryDesc> Triangles) override {
    if (auto Err = validateBLASGeometry(Triangles))
      return Err;

    llvm::SmallVector<VkAccelerationStructureGeometryKHR> Geoms;
    Geoms.reserve(Triangles.size());

    llvm::SmallVector<uint32_t> MaxPrimCounts;
    MaxPrimCounts.reserve(Triangles.size());

    for (const auto &T : Triangles) {
      VkAccelerationStructureGeometryKHR Geom = {};
      Geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      Geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      if (T.Opaque)
        Geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

      auto &Tri = Geom.geometry.triangles;
      Tri.sType =
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
      // Device addresses are not needed for the size query; they will be
      // populated at build time.
      Tri.vertexStride = T.VertexStride;
      Tri.maxVertex = T.VertexCount - 1;
      Tri.vertexFormat = getVulkanFormat(T.VertexFormat);
      Tri.indexType = T.IndexBuffer ? getVulkanIndexType(T.IdxFormat)
                                    : VK_INDEX_TYPE_NONE_KHR;

      Geoms.push_back(Geom);
      MaxPrimCounts.push_back(T.IndexBuffer ? T.IndexCount / 3
                                            : T.VertexCount / 3);
    }

    return queryBLASPrebuildSize(Geoms, MaxPrimCounts);
  }

  llvm::Expected<AccelerationStructureSizes>
  getBLASBuildSizes(llvm::ArrayRef<AABBGeometryDesc> AABBs) override {
    if (auto Err = validateBLASGeometry(AABBs))
      return Err;

    llvm::SmallVector<VkAccelerationStructureGeometryKHR> Geoms;
    Geoms.reserve(AABBs.size());

    llvm::SmallVector<uint32_t> MaxPrimCounts;
    MaxPrimCounts.reserve(AABBs.size());

    for (const auto &A : AABBs) {
      VkAccelerationStructureGeometryKHR Geom = {};
      Geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      Geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
      if (A.Opaque)
        Geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

      auto &Aabbs = Geom.geometry.aabbs;
      Aabbs.sType =
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
      Aabbs.stride = A.AABBStride;

      Geoms.push_back(Geom);
      MaxPrimCounts.push_back(A.AABBCount);
    }

    return queryBLASPrebuildSize(Geoms, MaxPrimCounts);
  }

private:
  AccelerationStructureSizes queryBLASPrebuildSize(
      llvm::ArrayRef<VkAccelerationStructureGeometryKHR> Geoms,
      llvm::ArrayRef<uint32_t> MaxPrimCounts) {
    VkAccelerationStructureBuildGeometryInfoKHR BuildInfo = {};
    BuildInfo.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    BuildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    BuildInfo.geometryCount = Geoms.size();
    BuildInfo.pGeometries = Geoms.data();

    VkAccelerationStructureBuildSizesInfoKHR SizesInfo = {};
    SizesInfo.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;

    AS.GetBuildSizes(Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                     &BuildInfo, MaxPrimCounts.data(), &SizesInfo);

    return {SizesInfo.accelerationStructureSize, SizesInfo.buildScratchSize,
            SizesInfo.updateScratchSize};
  }

  llvm::Expected<std::unique_ptr<offloadtest::AccelerationStructure>>
  allocateAS(const AccelerationStructureSizes &Sizes,
             VkAccelerationStructureTypeKHR Type, const char *Kind) {
    if (!HasASSupport)
      return llvm::createStringError(
          std::errc::not_supported,
          "Ray tracing is not supported on this device.");

    auto BufOrErr = createBufferWithDeviceAddress(
        Sizes.ResultDataMaxSizeInBytes,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    if (!BufOrErr)
      return BufOrErr.takeError();

    VkAccelerationStructureCreateInfoKHR CreateInfo = {};
    CreateInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    CreateInfo.buffer = BufOrErr->Buffer;
    CreateInfo.size = Sizes.ResultDataMaxSizeInBytes;
    CreateInfo.type = Type;

    VkAccelerationStructureKHR AccelStruct = VK_NULL_HANDLE;
    if (auto Err =
            VK::toError(AS.Create(Device, &CreateInfo, nullptr, &AccelStruct),
                        "Failed to create " + llvm::Twine(Kind) + ".")) {
      vkDestroyBuffer(Device, BufOrErr->Buffer, nullptr);
      vkFreeMemory(Device, BufOrErr->Memory, nullptr);
      return Err;
    }
    VkAccelerationStructureDeviceAddressInfoKHR AddrInfo = {};
    AddrInfo.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    AddrInfo.accelerationStructure = AccelStruct;
    const VkDeviceAddress DevAddr = AS.GetDeviceAddress(Device, &AddrInfo);

    return std::make_unique<VulkanAccelerationStructure>(
        Device, AccelStruct, BufOrErr->Buffer, BufOrErr->Memory, DevAddr,
        AS.Destroy, Sizes);
  }

public:
  llvm::Expected<AccelerationStructureSizes>
  getTLASBuildSizes(uint32_t InstanceCount) override {
    VkAccelerationStructureGeometryKHR Geom = {};
    Geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    Geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    Geom.geometry.instances.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR BuildInfo = {};
    BuildInfo.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    BuildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    BuildInfo.geometryCount = 1;
    BuildInfo.pGeometries = &Geom;

    VkAccelerationStructureBuildSizesInfoKHR SizesInfo = {};
    SizesInfo.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;

    AS.GetBuildSizes(Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                     &BuildInfo, &InstanceCount, &SizesInfo);

    return AccelerationStructureSizes{SizesInfo.accelerationStructureSize,
                                      SizesInfo.buildScratchSize,
                                      SizesInfo.updateScratchSize};
  }

  llvm::Expected<std::unique_ptr<offloadtest::AccelerationStructure>>
  createBLAS(const AccelerationStructureSizes &Sizes) override {
    return allocateAS(Sizes, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                      "BLAS");
  }

  llvm::Expected<std::unique_ptr<offloadtest::AccelerationStructure>>
  createTLAS(const AccelerationStructureSizes &Sizes) override {
    return allocateAS(Sizes, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                      "TLAS");
  }

  llvm::Expected<BufferRef> createBuffer(VkBufferUsageFlags Usage,
                                         VkMemoryPropertyFlags MemoryFlags,
                                         size_t Size, void *Data = nullptr,
                                         VkMemoryAllocateFlags AllocFlags = 0) {
    VkBuffer Buffer;
    VkDeviceMemory Memory;
    VkBufferCreateInfo BufferInfo = {};
    BufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    BufferInfo.size = Size;
    BufferInfo.usage = Usage;
    BufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (auto Err =
            VK::toError(vkCreateBuffer(Device, &BufferInfo, nullptr, &Buffer),
                        "Could not create buffer."))
      return Err;

    VkMemoryRequirements MemReqs;
    vkGetBufferMemoryRequirements(Device, Buffer, &MemReqs);

    VkMemoryAllocateFlagsInfo FlagsInfo = {};
    VkMemoryAllocateInfo AllocInfo = {};
    AllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    AllocInfo.allocationSize = MemReqs.size;
    if (AllocFlags) {
      FlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
      FlagsInfo.flags = AllocFlags;
      AllocInfo.pNext = &FlagsInfo;
    }

    llvm::Expected<uint32_t> MemIdx =
        getMemoryIndex(PhysicalDevice, MemReqs.memoryTypeBits, MemoryFlags);
    if (!MemIdx)
      return MemIdx.takeError();

    AllocInfo.memoryTypeIndex = *MemIdx;

    if (auto Err =
            VK::toError(vkAllocateMemory(Device, &AllocInfo, nullptr, &Memory),
                        "Memory allocation failed."))
      return Err;
    if (Data) {
      void *Dst = nullptr;
      if (auto Err = VK::toError(
              vkMapMemory(Device, Memory, 0, VK_WHOLE_SIZE, 0, &Dst),
              "Failed to map memory."))
        return Err;
      memcpy(Dst, Data, Size);

      VkMappedMemoryRange Range = {};
      Range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      Range.memory = Memory;
      Range.offset = 0;
      Range.size = VK_WHOLE_SIZE;
      vkFlushMappedMemoryRanges(Device, 1, &Range);

      vkUnmapMemory(Device, Memory);
    }

    if (auto Err = VK::toError(vkBindBufferMemory(Device, Buffer, Memory, 0),
                               "Failed to bind buffer to memory."))
      return Err;

    return BufferRef{Buffer, Memory};
  }

  llvm::Expected<ResourceRef> createImage(Resource &R, BufferRef &Host,
                                          int UsageOverride = 0) {
    const offloadtest::CPUBuffer &B = *R.BufferPtr;
    if (B.Format == DataFormat::Depth32 && R.isReadWrite())
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Image memory allocation failed.");
    VkImageCreateInfo ImageCreateInfo = {};
    ImageCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ImageCreateInfo.imageType = getVKImageType(R.Kind);
    ImageCreateInfo.format = getVKFormat(B.Format, B.Channels);
    ImageCreateInfo.mipLevels = B.OutputProps.MipLevels;
    ImageCreateInfo.arrayLayers = R.getTextureArraySlices();
    if (R.isTextureCube())
      ImageCreateInfo.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ImageCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    ImageCreateInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    ImageCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // Set initial layout of the image to undefined
    ImageCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ImageCreateInfo.extent = {static_cast<uint32_t>(B.OutputProps.Width),
                              static_cast<uint32_t>(B.OutputProps.Height),
                              static_cast<uint32_t>(B.OutputProps.Depth)};
    if (UsageOverride == 0) {
      ImageCreateInfo.usage =
          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
          (R.isReadWrite()
               ? (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
               : VK_IMAGE_USAGE_SAMPLED_BIT);
    } else {
      ImageCreateInfo.usage = UsageOverride;
    }

    VkImage Image;
    if (auto Err = VK::toError(
            vkCreateImage(Device, &ImageCreateInfo, nullptr, &Image),
            "Failed to create image."))
      return Err;

    VkSampler Sampler = 0;

    VkMemoryRequirements MemReqs;
    vkGetImageMemoryRequirements(Device, Image, &MemReqs);
    VkMemoryAllocateInfo AllocInfo = {};
    AllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    AllocInfo.allocationSize = MemReqs.size;

    VkDeviceMemory Memory;
    if (auto Err =
            VK::toError(vkAllocateMemory(Device, &AllocInfo, nullptr, &Memory),
                        "Image memory allocation failed."))
      return Err;
    if (auto Err = VK::toError(vkBindImageMemory(Device, Image, Memory, 0),
                               "Image memory binding failed."))
      return Err;

    return ResourceRef(Host, ImageRef{Image, Sampler, Memory});
  }

  llvm::Expected<ResourceRef> createSampler(Resource &R, BufferRef &Host) {
    VkSamplerCreateInfo SamplerInfo = {};
    SamplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    const YAMLSampler &S = *R.SamplerPtr;
    SamplerInfo.magFilter = getVKFilter(S.MagFilter);
    SamplerInfo.minFilter = getVKFilter(S.MinFilter);
    SamplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    SamplerInfo.addressModeU = getVKAddressMode(S.Address);
    SamplerInfo.addressModeV = getVKAddressMode(S.Address);
    SamplerInfo.addressModeW = getVKAddressMode(S.Address);
    SamplerInfo.mipLodBias = S.MipLODBias;
    SamplerInfo.anisotropyEnable = VK_FALSE;
    SamplerInfo.maxAnisotropy = 1.0f;
    SamplerInfo.compareEnable =
        S.Kind == SamplerKind::SamplerComparison ? VK_TRUE : VK_FALSE;
    SamplerInfo.compareOp = getVKCompareOp(S.ComparisonOp);
    SamplerInfo.minLod = S.MinLOD;
    SamplerInfo.maxLod = S.MaxLOD;
    SamplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    SamplerInfo.unnormalizedCoordinates = VK_FALSE;

    VkSampler Sampler;
    if (auto Err = VK::toError(
            vkCreateSampler(Device, &SamplerInfo, nullptr, &Sampler),
            "Failed to create sampler."))
      return Err;

    return ResourceRef(Host, ImageRef{0, Sampler, 0});
  }

  llvm::Expected<std::unique_ptr<AccelerationStructure>>
  createAS(uint32_t InstanceCount) {
    auto SizesOrErr = getTLASBuildSizes(InstanceCount);
    if (!SizesOrErr)
      return SizesOrErr.takeError();
    return createTLAS(*SizesOrErr);
  }

  llvm::Error createResource(Resource &R, InvocationState &IS) {
    // Samplers don't have backing data buffers, so handle them separately
    if (R.isSampler()) {
      ResourceBundle Bundle{getDescriptorType(R.Kind), 0, nullptr};
      BufferRef HostBuf = {0, 0};
      auto ExSamplerRef = createSampler(R, HostBuf);
      if (!ExSamplerRef)
        return ExSamplerRef.takeError();
      Bundle.ResourceRefs.push_back(*ExSamplerRef);
      IS.Resources.push_back(Bundle);
      return llvm::Error::success();
    }

    ResourceBundle Bundle{getDescriptorType(R.Kind), R.size(), R.BufferPtr};
    for (auto &ResData : R.BufferPtr->Data) {
      auto ExHostBuf = createBuffer(
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, R.size(), ResData.get());
      if (!ExHostBuf)
        return ExHostBuf.takeError();

      if (R.isTexture()) {
        auto ExImageRef = createImage(R, *ExHostBuf);
        if (!ExImageRef)
          return ExImageRef.takeError();

        // Sampled textures use combined-image-sampler descriptors and need
        // both valid image and sampler handles.
        if (R.isSampledTexture()) {
          BufferRef NullHost = {0, 0};
          auto ExSamplerRef = createSampler(R, NullHost);
          if (!ExSamplerRef)
            return ExSamplerRef.takeError();
          ExImageRef->Image.Sampler = ExSamplerRef->Image.Sampler;
        }

        Bundle.ResourceRefs.push_back(*ExImageRef);
      } else {
        auto ExDeviceBuf = createBuffer(
            getFlagBits(R.Kind) | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.size());
        if (!ExDeviceBuf)
          return ExDeviceBuf.takeError();
        VkBufferCopy Copy = {};
        Copy.size = R.size();
        vkCmdCopyBuffer(IS.CB->CmdBuffer, ExHostBuf->Buffer,
                        ExDeviceBuf->Buffer, 1, &Copy);
        Bundle.ResourceRefs.emplace_back(*ExHostBuf, *ExDeviceBuf);
      }
    }
    if (R.HasCounter) {
      for (uint32_t I = 0; I < R.getArraySize(); ++I) {
        uint32_t CounterValue = 0;
        auto ExHostBuf = createBuffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                      sizeof(uint32_t), &CounterValue);
        if (!ExHostBuf)
          return ExHostBuf.takeError();

        auto ExDeviceBuf = createBuffer(
            getFlagBits(R.Kind) | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, sizeof(uint32_t));
        if (!ExDeviceBuf)
          return ExDeviceBuf.takeError();
        VkBufferCopy Copy = {};
        Copy.size = sizeof(uint32_t);
        vkCmdCopyBuffer(IS.CB->CmdBuffer, ExHostBuf->Buffer,
                        ExDeviceBuf->Buffer, 1, &Copy);
        Bundle.CounterResourceRefs.emplace_back(*ExHostBuf, *ExDeviceBuf);
      }
    }
    IS.Resources.push_back(Bundle);
    return llvm::Error::success();
  }

  llvm::Error createRenderTarget(Pipeline &P, InvocationState &IS) {
    if (!P.Bindings.RTargetBufferPtr)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "No render target bound for graphics pipeline.");
    const CPUBuffer &RTBuf = *P.Bindings.RTargetBufferPtr;

    auto TexOrErr = offloadtest::createRenderTargetFromCPUBuffer(
        *this, RTBuf, P.Bindings.SampleCount);
    if (!TexOrErr)
      return TexOrErr.takeError();

    IS.RenderTarget = std::move(*TexOrErr);

    if (P.Bindings.SampleCount > 1) {
      auto ResolveOrErr =
          offloadtest::createRenderTargetFromCPUBuffer(*this, RTBuf);
      if (!ResolveOrErr)
        return ResolveOrErr.takeError();
      IS.ResolveTarget = std::move(*ResolveOrErr);
    }

    // Create a host-visible staging buffer for readback.
    BufferCreateDesc BufDesc = {};
    BufDesc.Location = MemoryLocation::GpuToCpu;
    BufDesc.Usage = BufferUsage::Storage;
    auto BufOrErr = createBuffer("RTReadback", BufDesc, RTBuf.size());
    if (!BufOrErr)
      return BufOrErr.takeError();
    IS.RTReadback = std::move(*BufOrErr);

    return llvm::Error::success();
  }

  llvm::Error createDepthStencil(Pipeline &P, InvocationState &IS) {
    auto TexOrErr = offloadtest::createDefaultDepthStencilTarget(
        *this, P.Bindings.RTargetBufferPtr->OutputProps.Width,
        P.Bindings.RTargetBufferPtr->OutputProps.Height, P.Bindings.SampleCount,
        static_cast<uint8_t>(P.Stencil ? P.Stencil->ClearValue : 0));
    if (!TexOrErr)
      return TexOrErr.takeError();
    IS.DepthStencil = std::move(*TexOrErr);
    return llvm::Error::success();
  }

  llvm::Error createResources(Pipeline &P, InvocationState &IS) {
    const llvm::TimeTraceScope Scope("CreateResources", "Vulkan");
    for (auto &D : P.Sets) {
      for (auto &R : D.Resources) {
        if (R.isAccelerationStructure()) {
          assert(R.TLASPtr && "AS resource must be resolved to a TLAS");
          const TLASDesc &TD = *R.TLASPtr;
          ResourceBundle Bundle{getDescriptorType(R.Kind), 0, nullptr};
          llvm::SmallVector<std::unique_ptr<AccelerationStructure>> Handles;
          Handles.reserve(TD.ArraySize);
          for (uint32_t Elt = 0; Elt < TD.ArraySize; ++Elt) {
            auto ASOrErr =
                createAS(static_cast<uint32_t>(TD.Instances[Elt].size()));
            if (!ASOrErr)
              return ASOrErr.takeError();
            auto *VkAS =
                llvm::cast<VulkanAccelerationStructure>(ASOrErr->get());
            Bundle.ResourceRefs.push_back(ResourceRef{VkAS});
            Handles.push_back(std::move(*ASOrErr));
          }
          IS.Resources.push_back(std::move(Bundle));
          auto Inserted = IS.TLASes.try_emplace(TD.Name, std::move(Handles));
          assert(Inserted.second && "TLAS bound to multiple resources NYI");
          (void)Inserted;
          continue;
        }
        if (auto Err = createResource(R, IS))
          return Err;
      }
    }

    if (P.isRaster()) {
      if (auto Err = createRenderTarget(P, IS))
        return Err;
      // TODO: Always created for graphics pipelines. Consider making this
      // conditional on the pipeline definition.
      if (auto Err = createDepthStencil(P, IS))
        return Err;
    }

    if (P.isTraditionalRaster() && P.Bindings.VertexBufferPtr) {
      const CPUBuffer *VBuffer = P.Bindings.VertexBufferPtr;

      BufferCreateDesc BufDesc = {};
      BufDesc.Location = MemoryLocation::CpuToGpu;
      BufDesc.Usage = BufferUsage::VertexBuffer;
      auto BufOrErr = createBufferWithData(*this, "VertexBuffer", BufDesc,
                                           VBuffer->Data[0].get(),
                                           VBuffer->size(), nullptr, nullptr);
      if (!BufOrErr)
        return BufOrErr.takeError();
      IS.VB = std::move(*BufOrErr);
      llvm::outs() << "Vertex buffer created.\n";
    }

    return llvm::Error::success();
  }

  llvm::Error createDescriptorPool(Pipeline &P, InvocationState &IS) {
    const llvm::TimeTraceScope Scope("PrepareCommands",
                                     "Vulkan descriptor pool");

    constexpr VkDescriptorType DescriptorTypes[] = {
        VK_DESCRIPTOR_TYPE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    constexpr size_t DescriptorTypesSize =
        sizeof(DescriptorTypes) / sizeof(VkDescriptorType);
    uint32_t DescriptorCounts[DescriptorTypesSize] = {0};
    // VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR has an out-of-range enum
    // value (1000150000), so it can't share the indexed array above.
    uint32_t ASDescriptorCount = 0;
    for (const auto &S : P.Sets) {
      for (const auto &R : S.Resources) {
        // Heap-indexed resources are accounted for by the heap sizes below.
        if (R.HeapIndex)
          continue;
        if (R.isAccelerationStructure()) {
          ASDescriptorCount += R.getArraySize();
          continue;
        }
        DescriptorCounts[getDescriptorType(R.Kind)] += R.getArraySize();
        if (R.HasCounter)
          DescriptorCounts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] +=
              R.getArraySize();
      }
    }
    const DescriptorHeapLayout &HL = IS.HeapLayout;
    if (HL.hasResourceHeap() && !HL.needsMutableDescriptorType())
      DescriptorCounts[HL.getResourceHeapDescriptorType()] +=
          HL.ResourceHeapSize;
    if (HL.hasSamplerHeap())
      DescriptorCounts[VK_DESCRIPTOR_TYPE_SAMPLER] += HL.SamplerHeapSize;
    if (HL.hasCounterHeap())
      DescriptorCounts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] += HL.CounterHeapSize;

    llvm::SmallVector<VkDescriptorPoolSize> PoolSizes;
    for (const VkDescriptorType Type : DescriptorTypes) {
      if (DescriptorCounts[Type] > 0) {
        llvm::outs() << "Descriptors: { type = " << Type
                     << ", count = " << DescriptorCounts[Type] << " }\n";
        VkDescriptorPoolSize PoolSize = {};
        PoolSize.type = Type;
        PoolSize.descriptorCount = DescriptorCounts[Type];
        PoolSizes.push_back(PoolSize);
      }
    }
    if (ASDescriptorCount > 0) {
      llvm::outs() << "Descriptors: { type = ACCELERATION_STRUCTURE_KHR"
                   << ", count = " << ASDescriptorCount << " }\n";
      PoolSizes.push_back(
          {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, ASDescriptorCount});
    }

    llvm::SmallVector<VkMutableDescriptorTypeListEXT, 8> MutableLists;
    VkMutableDescriptorTypeCreateInfoEXT MutableCI = {};
    if (HL.needsMutableDescriptorType()) {
      llvm::outs() << "Descriptors: { type = MUTABLE_EXT"
                   << ", count = " << HL.ResourceHeapSize << " }\n";
      PoolSizes.push_back(
          {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, HL.ResourceHeapSize});
      MutableLists.assign(PoolSizes.size(), VkMutableDescriptorTypeListEXT{});
      MutableLists.back().descriptorTypeCount =
          static_cast<uint32_t>(HL.ResourceHeapTypes.size());
      MutableLists.back().pDescriptorTypes = HL.ResourceHeapTypes.data();
      MutableCI.sType =
          VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
      MutableCI.mutableDescriptorTypeListCount =
          static_cast<uint32_t>(MutableLists.size());
      MutableCI.pMutableDescriptorTypeLists = MutableLists.data();
    }

    if (P.Sets.size() > 0) {
      VkDescriptorPoolCreateInfo PoolCreateInfo = {};
      PoolCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      PoolCreateInfo.poolSizeCount = PoolSizes.size();
      PoolCreateInfo.pPoolSizes = PoolSizes.data();
      PoolCreateInfo.maxSets = P.Sets.size();
      if (HL.needsMutableDescriptorType())
        PoolCreateInfo.pNext = &MutableCI;
      if (auto Err = VK::toError(vkCreateDescriptorPool(Device, &PoolCreateInfo,
                                                        nullptr, &IS.Pool),
                                 "Failed to create descriptor pool."))
        return Err;
    }
    return llvm::Error::success();
  }

  llvm::Error createDescriptorSets(Pipeline &P, InvocationState &IS) {
    const llvm::TimeTraceScope Scope("PrepareCommands",
                                     "Vulkan descriptor sets");
    if (P.Sets.size() == 0)
      return llvm::Error::success();

    const VulkanPipelineState &VulkanPipeline =
        llvm::cast<VulkanPipelineState>(*IS.Pipeline.get());

    VkDescriptorSetAllocateInfo DSAllocInfo = {};
    DSAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    DSAllocInfo.descriptorPool = IS.Pool;
    DSAllocInfo.descriptorSetCount = VulkanPipeline.SetLayouts.size();
    DSAllocInfo.pSetLayouts = VulkanPipeline.SetLayouts.data();
    assert(IS.DescriptorSets.empty());
    IS.DescriptorSets.insert(IS.DescriptorSets.begin(),
                             VulkanPipeline.SetLayouts.size(),
                             VkDescriptorSet());
    llvm::outs() << "Num Descriptor sets: " << VulkanPipeline.SetLayouts.size()
                 << "\n";
    if (auto Err =
            VK::toError(vkAllocateDescriptorSets(Device, &DSAllocInfo,
                                                 IS.DescriptorSets.data()),
                        "Failed to allocate descriptor sets."))
      return Err;

    // Calculate the number of infos/views we are going to need for each type
    uint32_t ImageInfoCount = 0;
    uint32_t BufferInfoCount = 0;
    uint32_t BufferViewCount = 0;
    uint32_t ASInfoCount = 0;
    uint32_t ASHandleCount = 0;
    for (auto &D : P.Sets) {
      for (auto &R : D.Resources) {
        if (R.isAccelerationStructure()) {
          ASInfoCount += 1;
          ASHandleCount += R.getArraySize();
          continue;
        }
        if (R.isSampler()) {
          ImageInfoCount += 1;
          continue;
        }
        const uint32_t Count = R.getArraySize();
        if (R.isTexture())
          ImageInfoCount += Count;
        else if (R.isRaw())
          BufferInfoCount += Count;
        else
          BufferViewCount += Count;
        if (R.HasCounter)
          BufferInfoCount += Count;
      }
    }

    // reserve enough space for the descriptor infos so it never needs to be
    // resized (we need the memory fixed in place)
    llvm::SmallVector<VkDescriptorImageInfo> ImageInfos;
    llvm::SmallVector<VkDescriptorBufferInfo> BufferInfos;
    llvm::SmallVector<VkBufferView> BufferViews;
    llvm::SmallVector<VkWriteDescriptorSetAccelerationStructureKHR> ASInfos;
    llvm::SmallVector<VkAccelerationStructureKHR> ASHandles;
    ImageInfos.reserve(ImageInfoCount);
    BufferInfos.reserve(BufferInfoCount);
    BufferViews.reserve(BufferViewCount);
    ASInfos.reserve(ASInfoCount);
    ASHandles.reserve(ASHandleCount);

    llvm::SmallVector<VkWriteDescriptorSet> WriteDescriptors;
    WriteDescriptors.reserve(ImageInfoCount + BufferInfoCount +
                             BufferViewCount + ASInfoCount);
    assert(IS.BufferViews.empty());

    uint32_t OverallResIdx = 0;
    for (uint32_t SetIdx = 0; SetIdx < P.Sets.size(); ++SetIdx) {
      for (uint32_t RIdx = 0; RIdx < P.Sets[SetIdx].Resources.size();
           ++RIdx, ++OverallResIdx) {
        const Resource &R = P.Sets[SetIdx].Resources[RIdx];
        if (R.isAccelerationStructure()) {
          assert(!R.HeapIndex && "AS heap indexing is rejected earlier");
          const auto &Refs = IS.Resources[OverallResIdx].ResourceRefs;
          assert(Refs.size() == R.getArraySize() &&
                 "AS bundle must hold one ResourceRef per array element");
          const size_t HandleStart = ASHandles.size();
          for (const auto &Ref : Refs) {
            assert(Ref.AS && "AS ResourceRef missing AS handle");
            ASHandles.push_back(Ref.AS->AccelStruct);
          }
          VkWriteDescriptorSetAccelerationStructureKHR ASWrite = {};
          ASWrite.sType =
              VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
          ASWrite.accelerationStructureCount = R.getArraySize();
          ASWrite.pAccelerationStructures = &ASHandles[HandleStart];
          ASInfos.push_back(ASWrite);

          VkWriteDescriptorSet WDS = {};
          WDS.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          WDS.pNext = &ASInfos.back();
          WDS.dstSet = IS.DescriptorSets[SetIdx];
          WDS.dstBinding = R.VKBinding->Binding;
          WDS.descriptorCount = R.getArraySize();
          WDS.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
          llvm::outs() << "Updating AS Descriptor [" << OverallResIdx << "] { "
                       << SetIdx << ", " << RIdx
                       << " } count = " << R.getArraySize() << "\n";
          WriteDescriptors.push_back(WDS);
          continue;
        }
        uint32_t IndexOfFirstBufferDataInArray;
        if (R.isSampler()) {
          IndexOfFirstBufferDataInArray = ImageInfos.size();
          for (auto &ResRef : IS.Resources[OverallResIdx].ResourceRefs) {
            const VkDescriptorImageInfo ImageInfo = {
                ResRef.Image.Sampler, 0,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            ImageInfos.push_back(ImageInfo);
          }
        } else if (R.isTexture()) {
          VkImageViewCreateInfo ViewCreateInfo = {};
          ViewCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
          ViewCreateInfo.viewType = getImageViewType(R.Kind);
          ViewCreateInfo.format =
              getVKFormat(R.BufferPtr->Format, R.BufferPtr->Channels);
          ViewCreateInfo.components = {
              VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
              VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
          ViewCreateInfo.subresourceRange.aspectMask =
              R.BufferPtr->Format == DataFormat::Depth32
                  ? VK_IMAGE_ASPECT_DEPTH_BIT
                  : VK_IMAGE_ASPECT_COLOR_BIT;
          ViewCreateInfo.subresourceRange.baseMipLevel = 0;
          ViewCreateInfo.subresourceRange.baseArrayLayer = 0;
          ViewCreateInfo.subresourceRange.layerCount =
              R.getTextureArraySlices();
          ViewCreateInfo.subresourceRange.levelCount =
              R.BufferPtr->OutputProps.MipLevels;
          IndexOfFirstBufferDataInArray = ImageInfos.size();
          for (auto &ResRef : IS.Resources[OverallResIdx].ResourceRefs) {
            ViewCreateInfo.image = ResRef.Image.Image;
            VkImageView View = {0};
            if (auto Err = VK::toError(
                    vkCreateImageView(Device, &ViewCreateInfo, nullptr, &View),
                    "Failed to create image view."))
              return Err;
            const VkDescriptorImageInfo ImageInfo = {ResRef.Image.Sampler, View,
                                                     VK_IMAGE_LAYOUT_GENERAL};
            IS.ImageViews.push_back(View);
            ImageInfos.push_back(ImageInfo);
          }
        } else if (R.isRaw()) {
          IndexOfFirstBufferDataInArray = BufferInfos.size();
          for (auto ResRef : IS.Resources[OverallResIdx].ResourceRefs) {
            const VkDescriptorBufferInfo BI = {ResRef.Device.Buffer, 0,
                                               VK_WHOLE_SIZE};
            BufferInfos.push_back(BI);
          }
        } else {
          VkBufferViewCreateInfo ViewCreateInfo = {};
          const VkFormat Format =
              getVKFormat(R.BufferPtr->Format, R.BufferPtr->Channels);
          ViewCreateInfo.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
          ViewCreateInfo.format = Format;
          ViewCreateInfo.range = VK_WHOLE_SIZE;
          VkBufferView View = {0};
          IndexOfFirstBufferDataInArray = BufferViews.size();
          for (auto &ResRef : IS.Resources[OverallResIdx].ResourceRefs) {
            ViewCreateInfo.buffer = ResRef.Device.Buffer;
            if (auto Err = VK::toError(
                    vkCreateBufferView(Device, &ViewCreateInfo, nullptr, &View),
                    "Failed to create buffer view."))
              return Err;
            IS.BufferViews.push_back(View);
            BufferViews.push_back(View);
          }
        }

        VkWriteDescriptorSet WDS = {};
        WDS.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        if (R.HeapIndex) {
          // The heaps live in set 0 regardless of which set declared the
          // resource; the heap index selects the slot within the binding.
          assert(!IS.DescriptorSets.empty());
          WDS.dstSet = IS.DescriptorSets[0];
          WDS.dstBinding = R.isSampler() ? IS.HeapLayout.SamplerHeapBinding
                                         : IS.HeapLayout.ResourceHeapBinding;
          WDS.dstArrayElement = *R.HeapIndex;
        } else {
          WDS.dstSet = IS.DescriptorSets[SetIdx];
          WDS.dstBinding = R.VKBinding->Binding;
        }
        WDS.descriptorCount = R.getArraySize();
        WDS.descriptorType = getDescriptorType(R.Kind);
        if (R.isTexture() || R.isSampler())
          WDS.pImageInfo = &ImageInfos[IndexOfFirstBufferDataInArray];
        else if (R.isRaw())
          WDS.pBufferInfo = &BufferInfos[IndexOfFirstBufferDataInArray];
        else
          WDS.pTexelBufferView = &BufferViews[IndexOfFirstBufferDataInArray];
        llvm::outs() << "Updating Descriptor [" << OverallResIdx << "] { "
                     << SetIdx << ", " << RIdx << " }\n";
        WriteDescriptors.push_back(WDS);

        if (R.HasCounter) {
          IndexOfFirstBufferDataInArray = BufferInfos.size();
          for (auto ResRef : IS.Resources[OverallResIdx].CounterResourceRefs) {
            const VkDescriptorBufferInfo BI = {ResRef.Device.Buffer, 0,
                                               VK_WHOLE_SIZE};
            BufferInfos.push_back(BI);
          }

          VkWriteDescriptorSet CounterWDS = {};
          CounterWDS.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          if (R.HeapIndex) {
            // A heap-indexed counter sits at its resource's heap index in the
            // counter heap.
            CounterWDS.dstSet = IS.DescriptorSets[0];
            CounterWDS.dstBinding = IS.HeapLayout.CounterHeapBinding;
            CounterWDS.dstArrayElement = *R.HeapIndex;
          } else {
            CounterWDS.dstSet = IS.DescriptorSets[SetIdx];
            CounterWDS.dstBinding = *R.VKBinding->CounterBinding;
          }
          CounterWDS.descriptorCount = R.getArraySize();
          CounterWDS.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          CounterWDS.pBufferInfo = &BufferInfos[IndexOfFirstBufferDataInArray];
          llvm::outs() << "Updating Counter Descriptor [" << OverallResIdx
                       << "] { " << SetIdx << ", " << RIdx << " }\n";
          llvm::outs() << "Binding = " << CounterWDS.dstBinding << "\n";
          WriteDescriptors.push_back(CounterWDS);
        }
      }
    }
    assert(ImageInfos.size() == ImageInfoCount &&
           BufferInfos.size() == BufferInfoCount &&
           BufferViews.size() == BufferViewCount &&
           "size of buffer infos does not match expected count");

    llvm::outs() << "WriteDescriptors: " << WriteDescriptors.size() << "\n";
    vkUpdateDescriptorSets(Device, WriteDescriptors.size(),
                           WriteDescriptors.data(), 0, nullptr);
    return llvm::Error::success();
  }

  static llvm::Expected<VkSpecializationMapEntry>
  parseSpecializationConstant(const SpecializationConstant &SpecConst,
                              llvm::SmallVectorImpl<char> &SpecData) {
    VkSpecializationMapEntry Entry = {};
    Entry.constantID = SpecConst.ConstantID;
    Entry.offset = SpecData.size();
    switch (SpecConst.Type) {
    case DataFormat::Float32: {
      float Value = 0.0f;
      double Tmp = 0.0;
      if (llvm::StringRef(SpecConst.Value).getAsDouble(Tmp))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid float value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Value = static_cast<float>(Tmp);
      Entry.size = sizeof(float);
      SpecData.resize(SpecData.size() + sizeof(float));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(float));
      break;
    }
    case DataFormat::Float64: {
      double Value = 0.0;
      if (llvm::StringRef(SpecConst.Value).getAsDouble(Value))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid double value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Entry.size = sizeof(double);
      SpecData.resize(SpecData.size() + sizeof(double));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(double));
      break;
    }
    case DataFormat::Int16: {
      int16_t Value = 0;
      if (llvm::StringRef(SpecConst.Value).getAsInteger(0, Value))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid int16 value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Entry.size = sizeof(int16_t);
      SpecData.resize(SpecData.size() + sizeof(int16_t));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(int16_t));
      break;
    }
    case DataFormat::UInt16: {
      uint16_t Value = 0;
      if (llvm::StringRef(SpecConst.Value).getAsInteger(0, Value))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid uint16 value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Entry.size = sizeof(uint16_t);
      SpecData.resize(SpecData.size() + sizeof(uint16_t));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(uint16_t));
      break;
    }
    case DataFormat::Int32: {
      int32_t Value = 0;
      if (llvm::StringRef(SpecConst.Value).getAsInteger(0, Value))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid int32 value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Entry.size = sizeof(int32_t);
      SpecData.resize(SpecData.size() + sizeof(int32_t));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(int32_t));
      break;
    }
    case DataFormat::UInt32: {
      uint32_t Value = 0;
      if (llvm::StringRef(SpecConst.Value).getAsInteger(0, Value))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid uint32 value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Entry.size = sizeof(uint32_t);
      SpecData.resize(SpecData.size() + sizeof(uint32_t));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(uint32_t));
      break;
    }
    case DataFormat::Bool: {
      bool Value = false;
      if (llvm::StringRef(SpecConst.Value).getAsInteger(0, Value))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Invalid bool value for specialization constant '%s'",
            SpecConst.Value.c_str());
      Entry.size = sizeof(bool);
      SpecData.resize(SpecData.size() + sizeof(bool));
      memcpy(SpecData.data() + Entry.offset, &Value, sizeof(bool));
      break;
    }
    default:
      llvm_unreachable("Unsupported specialization constant type");
    }

    return Entry;
  }

  static llvm::Error parseSpecializationConstants(
      llvm::ArrayRef<SpecializationConstant> SpecializationConstants,
      llvm::SmallVectorImpl<VkSpecializationMapEntry> &SpecEntries,
      llvm::SmallVectorImpl<char> &SpecData, VkSpecializationInfo &SpecInfo) {

    if (SpecializationConstants.empty()) {
      SpecInfo = {};
      return llvm::Error::success();
    }

    llvm::DenseSet<uint32_t> SeenConstantIDs;
    for (const auto &SpecConst : SpecializationConstants) {
      if (!SeenConstantIDs.insert(SpecConst.ConstantID).second)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Test configuration contains multiple entries for "
            "specialization constant ID %u.",
            SpecConst.ConstantID);

      auto EntryOrErr = parseSpecializationConstant(SpecConst, SpecData);
      if (!EntryOrErr)
        return EntryOrErr.takeError();
      SpecEntries.push_back(*EntryOrErr);
    }

    SpecInfo.mapEntryCount = SpecEntries.size();
    SpecInfo.pMapEntries = SpecEntries.data();
    SpecInfo.dataSize = SpecData.size();
    SpecInfo.pData = SpecData.data();

    return llvm::Error::success();
  }

  void copyResourceDataToDevice(InvocationState &IS, ResourceBundle &R) {
    if (R.isSampler() || R.isAccelerationStructure())
      return;
    if (R.isImage()) {
      const offloadtest::CPUBuffer &B = *R.BufferPtr;
      const llvm::SmallVector<VkBufferImageCopy> Regions =
          getTextureCopyRegions(B);
      const VkImageSubresourceRange SubRange = getVKFullSubresourceRange(B);

      VkImageMemoryBarrier ImageBarrier = {};
      ImageBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

      ImageBarrier.subresourceRange = SubRange;
      ImageBarrier.srcAccessMask = 0;
      ImageBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      ImageBarrier.oldLayout = R.ImageLayout;
      ImageBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      R.ImageLayout = VK_IMAGE_LAYOUT_GENERAL;

      for (auto &ResRef : R.ResourceRefs) {
        ImageBarrier.image = ResRef.Image.Image;
        vkCmdPipelineBarrier(IS.CB->CmdBuffer, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &ImageBarrier);

        vkCmdCopyBufferToImage(IS.CB->CmdBuffer, ResRef.Host.Buffer,
                               ResRef.Image.Image, VK_IMAGE_LAYOUT_GENERAL,
                               Regions.size(), Regions.data());
      }

      ImageBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      ImageBarrier.dstAccessMask =
          VK_ACCESS_SHADER_READ_BIT |
          (R.isReadWrite() ? VK_ACCESS_SHADER_WRITE_BIT : 0);
      ImageBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      ImageBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;

      for (auto &ResRef : R.ResourceRefs) {
        ImageBarrier.image = ResRef.Image.Image;
        vkCmdPipelineBarrier(IS.CB->CmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &ImageBarrier);
      }
      return;
    }
    VkBufferMemoryBarrier Barrier = {};
    Barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    Barrier.size = VK_WHOLE_SIZE;
    Barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    Barrier.dstAccessMask = 0;
    Barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    Barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    for (auto &ResRef : R.ResourceRefs) {
      Barrier.buffer = ResRef.Host.Buffer;
      vkCmdPipelineBarrier(IS.CB->CmdBuffer, VK_PIPELINE_STAGE_HOST_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                           1, &Barrier, 0, nullptr);
    }
  }

  // The legacy executeProgram path records raw barriers rather than using
  // ComputeEncoder's barrier tracking.
  void resolveMultisampledTexture(VkCommandBuffer CmdBuffer,
                                  const VulkanTexture &Src,
                                  const VulkanTexture &Dst,
                                  VkImageLayout SrcOldLayout,
                                  VkAccessFlags SrcAccessMask,
                                  VkPipelineStageFlags SrcStageMask) {
    VkImageMemoryBarrier Barriers[2] = {};
    Barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    Barriers[0].subresourceRange = Src.FullRange;
    Barriers[0].srcAccessMask = SrcAccessMask;
    Barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    Barriers[0].oldLayout = SrcOldLayout;
    Barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    Barriers[0].image = Src.Image;

    // The new resolve target has no contents to preserve.
    Barriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    Barriers[1].subresourceRange = Dst.FullRange;
    Barriers[1].srcAccessMask = 0;
    Barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    Barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    Barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    Barriers[1].image = Dst.Image;

    vkCmdPipelineBarrier(CmdBuffer, SrcStageMask,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 2, Barriers);

    VkImageResolve Region = {};
    Region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    Region.srcSubresource.layerCount = 1;
    Region.dstSubresource = Region.srcSubresource;
    Region.extent = {Src.Desc.Width, Src.Desc.Height, 1};
    vkCmdResolveImage(CmdBuffer, Src.Image,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, Dst.Image,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &Region);
  }

  // Record commands to copy a texture into a readback buffer.
  void copyTextureToReadback(VkCommandBuffer CmdBuffer,
                             const VulkanTexture &Tex,
                             const VulkanBuffer &Readback,
                             VkImageLayout OldLayout,
                             VkAccessFlags SrcAccessMask,
                             VkPipelineStageFlags SrcStageMask) {
    const VkImageAspectFlags AspectMask = isDepthFormat(Tex.Desc.Fmt)
                                              ? VK_IMAGE_ASPECT_DEPTH_BIT
                                              : VK_IMAGE_ASPECT_COLOR_BIT;

    // Transition texture to transfer source.
    VkImageSubresourceRange SubRange = {};
    SubRange.aspectMask = AspectMask;
    SubRange.baseMipLevel = 0;
    SubRange.levelCount = 1;
    SubRange.layerCount = 1;

    VkImageMemoryBarrier ImageBarrier = {};
    ImageBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    ImageBarrier.subresourceRange = SubRange;
    ImageBarrier.srcAccessMask = SrcAccessMask;
    ImageBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    ImageBarrier.oldLayout = OldLayout;
    ImageBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ImageBarrier.image = Tex.Image;
    vkCmdPipelineBarrier(CmdBuffer, SrcStageMask,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &ImageBarrier);

    // Copy image to readback buffer.
    VkBufferImageCopy Region = {};
    Region.imageSubresource.aspectMask = AspectMask;
    Region.imageSubresource.mipLevel = 0;
    Region.imageSubresource.baseArrayLayer = 0;
    Region.imageSubresource.layerCount = 1;
    Region.imageExtent.width = Tex.Desc.Width;
    Region.imageExtent.height = Tex.Desc.Height;
    Region.imageExtent.depth = 1;
    vkCmdCopyImageToBuffer(CmdBuffer, Tex.Image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           Readback.Buffer, 1, &Region);

    // Barrier to make the readback buffer visible to the host.  These
    // explicit HOST barriers are not managed by the encoder's barrier
    // tracking — they are recorded directly on the command buffer.
    VkBufferMemoryBarrier BufBarrier = {};
    BufBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    BufBarrier.size = VK_WHOLE_SIZE;
    BufBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    BufBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    BufBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    BufBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    BufBarrier.buffer = Readback.Buffer;
    vkCmdPipelineBarrier(CmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                         &BufBarrier, 0, nullptr);
  }

  void copyResourceDataToHost(InvocationState &IS, ResourceBundle &R) {
    if (!R.isReadWrite())
      return;
    if (R.isImage()) {
      const offloadtest::CPUBuffer &B = *R.BufferPtr;
      const VkImageSubresourceRange SubRange = getVKFullSubresourceRange(B);

      VkImageMemoryBarrier ImageBarrier = {};
      ImageBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

      ImageBarrier.subresourceRange = SubRange;
      ImageBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      ImageBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      ImageBarrier.oldLayout = R.ImageLayout;
      ImageBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      R.ImageLayout = VK_IMAGE_LAYOUT_GENERAL;

      for (auto &ResRef : R.ResourceRefs) {
        ImageBarrier.image = ResRef.Image.Image;
        vkCmdPipelineBarrier(IS.CB->CmdBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &ImageBarrier);
      }

      const llvm::SmallVector<VkBufferImageCopy> Regions =
          getTextureCopyRegions(B);

      for (auto &ResRef : R.ResourceRefs)
        vkCmdCopyImageToBuffer(IS.CB->CmdBuffer, ResRef.Image.Image,
                               VK_IMAGE_LAYOUT_GENERAL, ResRef.Host.Buffer,
                               Regions.size(), Regions.data());

      VkBufferMemoryBarrier Barrier = {};
      Barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      Barrier.size = VK_WHOLE_SIZE;
      Barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      Barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      Barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      Barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      for (auto &ResRef : R.ResourceRefs) {
        Barrier.buffer = ResRef.Host.Buffer;
        vkCmdPipelineBarrier(IS.CB->CmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                             &Barrier, 0, nullptr);
      }
      return;
    }
    VkBufferMemoryBarrier Barrier = {};
    Barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    Barrier.size = VK_WHOLE_SIZE;
    Barrier.srcAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    Barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    Barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    Barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    for (auto &ResRef : R.ResourceRefs) {
      Barrier.buffer = ResRef.Host.Buffer;
      vkCmdPipelineBarrier(IS.CB->CmdBuffer,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                           &Barrier, 0, nullptr);
    }
    VkBufferCopy CopyRegion = {};
    CopyRegion.size = R.size();
    for (auto &ResRef : R.ResourceRefs)
      vkCmdCopyBuffer(IS.CB->CmdBuffer, ResRef.Device.Buffer,
                      ResRef.Host.Buffer, 1, &CopyRegion);

    VkBufferCopy CounterCopyRegion = {};
    CounterCopyRegion.size = sizeof(uint32_t);
    for (auto &ResRef : R.CounterResourceRefs)
      vkCmdCopyBuffer(IS.CB->CmdBuffer, ResRef.Device.Buffer,
                      ResRef.Host.Buffer, 1, &CounterCopyRegion);

    Barrier.size = VK_WHOLE_SIZE;
    Barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    Barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    Barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    Barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    for (auto &ResRef : R.ResourceRefs) {
      Barrier.buffer = ResRef.Host.Buffer;
      vkCmdPipelineBarrier(IS.CB->CmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                           &Barrier, 0, nullptr);
    }
    for (auto &ResRef : R.CounterResourceRefs) {
      Barrier.buffer = ResRef.Host.Buffer;
      vkCmdPipelineBarrier(IS.CB->CmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                           &Barrier, 0, nullptr);
    }
  }

  // Timestamp queries for the executeProgram call in progress, when GPU
  // timings were asked for and the queue supports them.
  VkQueryPool TimestampPool = VK_NULL_HANDLE;
  uint32_t TimestampValidBits = 0;

  llvm::Error createTimestampQueries(VkCommandBuffer CB) {
    if (!CollectGPUTimings)
      return llvm::Error::success();
    uint32_t FamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(PhysicalDevice, &FamilyCount,
                                             nullptr);
    llvm::SmallVector<VkQueueFamilyProperties> Families(FamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(PhysicalDevice, &FamilyCount,
                                             Families.data());
    if (GraphicsQueue.QueueFamilyIdx >= FamilyCount)
      return llvm::Error::success();
    TimestampValidBits =
        Families[GraphicsQueue.QueueFamilyIdx].timestampValidBits;
    if (TimestampValidBits == 0 || Props.limits.timestampPeriod <= 0) {
      llvm::errs() << "warning: this queue does not support timestamps; no "
                      "GPU timings will be written.\n";
      return llvm::Error::success();
    }
    VkQueryPoolCreateInfo Info = {};
    Info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    Info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    Info.queryCount = static_cast<uint32_t>(GPUTimestamp::Count);
    if (auto Err = VK::toError(
            vkCreateQueryPool(Device, &Info, nullptr, &TimestampPool),
            "Could not create the timestamp query pool."))
      return Err;
    vkCmdResetQueryPool(CB, TimestampPool, 0, Info.queryCount);
    return llvm::Error::success();
  }

  // Bottom of pipe: the timestamp is written once everything recorded before
  // it has finished.
  void writeTimestamp(VkCommandBuffer CB, GPUTimestamp Point) {
    if (TimestampPool == VK_NULL_HANDLE)
      return;
    vkCmdWriteTimestamp(CB, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, TimestampPool,
                        static_cast<uint32_t>(Point));
  }

  llvm::Error readTimestamps() {
    if (TimestampPool == VK_NULL_HANDLE)
      return llvm::Error::success();
    constexpr uint32_t Count = static_cast<uint32_t>(GPUTimestamp::Count);
    uint64_t Ticks[Count] = {};
    if (auto Err =
            VK::toError(vkGetQueryPoolResults(
                            Device, TimestampPool, 0, Count, sizeof(Ticks),
                            Ticks, sizeof(uint64_t),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                        "Could not read the timestamp queries."))
      return Err;
    // timestampPeriod is nanoseconds per tick.
    recordGPUTimings(Ticks, 1e9 / Props.limits.timestampPeriod,
                     TimestampValidBits);
    return llvm::Error::success();
  }

  void destroyTimestampQueries() {
    if (TimestampPool != VK_NULL_HANDLE)
      vkDestroyQueryPool(Device, TimestampPool, nullptr);
    TimestampPool = VK_NULL_HANDLE;
  }

  llvm::Error createCommands(Pipeline &P, InvocationState &IS) {
    const llvm::TimeTraceScope Scope("PrepareCommands", "Vulkan execution");
    writeTimestamp(IS.CB->CmdBuffer, GPUTimestamp::Start);
    for (auto &R : IS.Resources)
      copyResourceDataToDevice(IS, R);

    const VkPipelineBindPoint BindPoint =
        P.isTraditionalRaster() ? VK_PIPELINE_BIND_POINT_GRAPHICS
        : P.isRayTracing()      ? VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
                                : VK_PIPELINE_BIND_POINT_COMPUTE;
    const VulkanPipelineState &VulkanPipeline =
        llvm::cast<VulkanPipelineState>(*IS.Pipeline.get());
    if (IS.DescriptorSets.size() > 0)
      vkCmdBindDescriptorSets(
          IS.CB->CmdBuffer, BindPoint, VulkanPipeline.Layout, 0,
          IS.DescriptorSets.size(), IS.DescriptorSets.data(), 0, 0);

    for (const auto &PCB : P.PushConstants) {
      llvm::SmallVector<uint8_t, 4> Data;
      PCB.getContent(Data);
      vkCmdPushConstants(IS.CB->CmdBuffer, VulkanPipeline.Layout,
                         getShaderStageFlag(PCB.Stage), 0, Data.size(),
                         Data.data());
    }

    writeTimestamp(IS.CB->CmdBuffer, GPUTimestamp::ExecuteBegin);
    if (P.isCompute()) {
      auto EncoderOrErr = IS.CB->createComputeEncoder();
      if (!EncoderOrErr)
        return EncoderOrErr.takeError();
      auto &Encoder = *EncoderOrErr.get();
      if (auto Err = Encoder.dispatch(
              *IS.Pipeline.get(), P.DispatchParameters.DispatchGroupCount[0],
              P.DispatchParameters.DispatchGroupCount[1],
              P.DispatchParameters.DispatchGroupCount[2]))
        return Err;
      Encoder.endEncoding();
      writeTimestamp(IS.CB->CmdBuffer, GPUTimestamp::ExecuteEnd);
      llvm::outs() << "Dispatched compute shader: { "
                   << P.DispatchParameters.DispatchGroupCount[0] << ", "
                   << P.DispatchParameters.DispatchGroupCount[1] << ", "
                   << P.DispatchParameters.DispatchGroupCount[2] << " }\n";
    } else if (P.isRayTracing()) {
      auto EncoderOrErr = IS.CB->createComputeEncoder();
      if (!EncoderOrErr)
        return EncoderOrErr.takeError();
      auto &Encoder = *EncoderOrErr.get();
      if (auto Err = Encoder.dispatchRays(
              *IS.Pipeline, *IS.SBT, P.DispatchParameters.DispatchGroupCount[0],
              P.DispatchParameters.DispatchGroupCount[1],
              P.DispatchParameters.DispatchGroupCount[2]))
        return Err;
      Encoder.endEncoding();
      writeTimestamp(IS.CB->CmdBuffer, GPUTimestamp::ExecuteEnd);
      llvm::outs() << "DispatchRays: { "
                   << P.DispatchParameters.DispatchGroupCount[0] << ", "
                   << P.DispatchParameters.DispatchGroupCount[1] << ", "
                   << P.DispatchParameters.DispatchGroupCount[2] << " }\n";
    } else if (P.isRaster()) {
      RenderPassBeginDesc BeginDesc = {};
      BeginDesc.Pass = IS.RenderPass.get();
      BeginDesc.ColorAttachments.push_back(IS.RenderTarget.get());
      BeginDesc.DepthStencil = IS.DepthStencil.get();

      auto EncOrErr = IS.CB->createRenderEncoder(BeginDesc);
      if (!EncOrErr)
        return EncOrErr.takeError();
      auto &Encoder = *EncOrErr.get();

      const llvm::SmallVector<Viewport> Viewports = P.Bindings.getViewports();
      const llvm::SmallVector<ScissorRect> Scissors = P.Bindings.getScissors();
      const uint32_t ViewportCount = P.Bindings.getViewportCount();
      assert(Viewports.size() == ViewportCount);
      assert(Scissors.size() == ViewportCount);
      Encoder.setViewports(Viewports);
      Encoder.setScissors(Scissors);

      if (P.isTraditionalRaster()) {
        if (IS.VB)
          Encoder.setVertexBuffer(0, IS.VB.get(), 0,
                                  P.Bindings.getVertexStride());

        if (auto Err =
                Encoder.drawInstanced(*IS.Pipeline.get(), P.getVertexCount(),
                                      /*InstanceCount=*/1))
          return Err;
      } else if (P.isMeshShaderRaster()) {
        if (auto Err = Encoder.dispatchMesh(
                *IS.Pipeline.get(), P.DispatchParameters.DispatchGroupCount[0],
                P.DispatchParameters.DispatchGroupCount[1],
                P.DispatchParameters.DispatchGroupCount[2]))
          return Err;
      }
      Encoder.endEncoding();
      writeTimestamp(IS.CB->CmdBuffer, GPUTimestamp::ExecuteEnd);

      if (IS.ResolveTarget) {
        resolveMultisampledTexture(
            IS.CB->CmdBuffer, llvm::cast<VulkanTexture>(*IS.RenderTarget),
            llvm::cast<VulkanTexture>(*IS.ResolveTarget),
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        copyTextureToReadback(
            IS.CB->CmdBuffer, llvm::cast<VulkanTexture>(*IS.ResolveTarget),
            llvm::cast<VulkanBuffer>(*IS.RTReadback),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
      } else {
        copyTextureToReadback(IS.CB->CmdBuffer,
                              llvm::cast<VulkanTexture>(*IS.RenderTarget),
                              llvm::cast<VulkanBuffer>(*IS.RTReadback),
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
      }
    }

    for (auto &R : IS.Resources)
      copyResourceDataToHost(IS, R);
    writeTimestamp(IS.CB->CmdBuffer, GPUTimestamp::End);
    return llvm::Error::success();
  }

  llvm::Error readBackData(Pipeline &P, InvocationState &IS) {
    const llvm::TimeTraceScope Scope("Readback", "Vulkan");
    uint32_t BufIdx = 0;
    for (auto &S : P.Sets) {
      for (int I = 0, E = S.Resources.size(); I < E; ++I, ++BufIdx) {
        const Resource &R = S.Resources[I];
        if (!R.isReadWrite())
          continue;
        VkMappedMemoryRange Range = {};
        Range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        Range.offset = 0;
        Range.size = VK_WHOLE_SIZE;
        auto &ResourceRef = IS.Resources[BufIdx].ResourceRefs;
        auto &DataSet = R.BufferPtr->Data;
        auto *ResRefIt = ResourceRef.begin();
        auto *DataIt = DataSet.begin();
        for (; ResRefIt != ResourceRef.end() && DataIt != DataSet.end();
             ++ResRefIt, ++DataIt) {
          void *Mapped = nullptr; // NOLINT(misc-const-correctness)
          vkMapMemory(Device, ResRefIt->Host.Memory, 0, VK_WHOLE_SIZE, 0,
                      &Mapped);
          Range.memory = ResRefIt->Host.Memory;
          vkInvalidateMappedMemoryRanges(Device, 1, &Range);
          memcpy(DataIt->get(), Mapped, R.size());
          vkUnmapMemory(Device, ResRefIt->Host.Memory);
        }
        if (R.HasCounter) {
          R.BufferPtr->Counters.clear();
          for (uint32_t I = 0; I < R.getArraySize(); ++I) {
            uint32_t *Mapped = nullptr; // NOLINT(misc-const-correctness)
            auto &CounterRef = IS.Resources[BufIdx].CounterResourceRefs[I];
            vkMapMemory(Device, CounterRef.Host.Memory, 0, VK_WHOLE_SIZE, 0,
                        (void **)&Mapped);
            Range.memory = CounterRef.Host.Memory;
            vkInvalidateMappedMemoryRanges(Device, 1, &Range);
            R.BufferPtr->Counters.push_back(*Mapped);
            vkUnmapMemory(Device, CounterRef.Host.Memory);
          }
        }
      }
    }

    // Copy back the frame buffer data if this was a graphics pipeline.
    if (P.isRaster()) {
      auto &Readback = llvm::cast<VulkanBuffer>(*IS.RTReadback);

      VkMappedMemoryRange Range = {};
      Range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      Range.offset = 0;
      Range.size = VK_WHOLE_SIZE;
      Range.memory = Readback.Memory;

      void *Mapped = nullptr; // NOLINT(misc-const-correctness)
      vkMapMemory(Device, Readback.Memory, 0, VK_WHOLE_SIZE, 0, &Mapped);
      vkInvalidateMappedMemoryRanges(Device, 1, &Range);

      auto *RT = P.Bindings.RTargetBufferPtr;
      RT->copyFromTexture(Mapped, RT->getImageRowBytes());
      vkUnmapMemory(Device, Readback.Memory);
    }
    return llvm::Error::success();
  }

  void cleanup(InvocationState &IS) {
    const llvm::TimeTraceScope Scope("Cleanup", "Vulkan");
    // Wait for all in-flight submissions to complete before destroying
    // resources. On the happy path the caller already waited, but this
    // handles early-return error paths.
    llvm::consumeError(GraphicsQueue.SubmitFence->waitForCompletion(
        GraphicsQueue.FenceCounter));
    for (auto &V : IS.BufferViews)
      vkDestroyBufferView(Device, V, nullptr);

    for (auto &V : IS.ImageViews)
      vkDestroyImageView(Device, V, nullptr);

    for (auto &R : IS.Resources) {
      // AS resources are owned by `IS.TLASes`; ResourceRef.AS is non-owning.
      if (R.isAccelerationStructure())
        continue;
      for (auto &ResRef : R.ResourceRefs) {
        if (R.isBuffer()) {
          vkDestroyBuffer(Device, ResRef.Device.Buffer, nullptr);
          vkFreeMemory(Device, ResRef.Device.Memory, nullptr);
        } else if (R.isSampler()) {
          vkDestroySampler(Device, ResRef.Image.Sampler, nullptr);
        } else if (R.DescriptorType ==
                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
          vkDestroySampler(Device, ResRef.Image.Sampler, nullptr);
          vkDestroyImage(Device, ResRef.Image.Image, nullptr);
          vkFreeMemory(Device, ResRef.Image.Memory, nullptr);
        } else {
          assert(R.isImage());
          vkDestroyImage(Device, ResRef.Image.Image, nullptr);
          vkFreeMemory(Device, ResRef.Image.Memory, nullptr);
        }
        vkDestroyBuffer(Device, ResRef.Host.Buffer, nullptr);
        vkFreeMemory(Device, ResRef.Host.Memory, nullptr);
      }
      for (auto &ResRef : R.CounterResourceRefs) {
        vkDestroyBuffer(Device, ResRef.Device.Buffer, nullptr);
        vkFreeMemory(Device, ResRef.Device.Memory, nullptr);
        vkDestroyBuffer(Device, ResRef.Host.Buffer, nullptr);
        vkFreeMemory(Device, ResRef.Host.Memory, nullptr);
      }
    }

    if (IS.Pool)
      vkDestroyDescriptorPool(Device, IS.Pool, nullptr);
  }

  llvm::Error executeProgram(Pipeline &P) override {
    InvocationState State;
    LastGPUTimings.reset();
    auto CleanupState = llvm::scope_exit([&]() {
      cleanup(State);
      destroyTimestampQueries();
      llvm::outs() << "Cleanup complete.\n";
    });

    auto CBOrErr = VulkanCommandBuffer::create(
        Device, GraphicsQueue.QueueFamilyIdx, CmdBeginDebugUtilsLabel,
        CmdEndDebugUtilsLabel, CmdInsertDebugUtilsLabel, MeshShaderFns);
    if (!CBOrErr)
      return CBOrErr.takeError();
    State.CB = std::move(*CBOrErr);
    State.CB->Dev = this;
    llvm::outs() << "Command buffer created.\n";

    if (auto Err = createResources(P, State))
      return Err;

    if (!P.AccelStructs.BLAS.empty() || !P.AccelStructs.TLAS.empty()) {
      auto EncOrErr = State.CB->createComputeEncoder();
      if (!EncOrErr)
        return EncOrErr.takeError();
      if (auto Err = offloadtest::buildPipelineAccelerationStructures(
              *this, **EncOrErr, P, State.BLASes, State.TLASes,
              State.ASInputBuffers))
        return Err;
      (*EncOrErr)->endEncoding();
    }

    BindingsDesc BindingsDesc = {};
    for (auto &S : P.Sets) {
      DescriptorSetLayoutDesc Layout;
      for (auto &R : S.Resources) {
        if (R.HeapIndex) {
          if (R.isAccelerationStructure())
            return llvm::createStringError(
                std::errc::invalid_argument,
                "Direct heap indexing of acceleration structures is not "
                "supported ('%s')",
                R.Name.c_str());
        } else {
          if (!R.VKBinding)
            return llvm::createStringError(std::errc::invalid_argument,
                                           "No VulkanBinding provided for '%s'",
                                           R.Name.c_str());
          if (R.HasCounter && !R.VKBinding->CounterBinding)
            return llvm::createStringError(
                std::errc::invalid_argument,
                "No CounterBinding provided for resource '%s' with a counter",
                R.Name.c_str());
          assert(R.DXBinding &&
                 "DXBinding must not be null when HeapIndex is not set.");
        }

        ResourceBindingDesc ResourceBinding = {};
        ResourceBinding.Kind = R.Kind;
        ResourceBinding.DXBinding = R.DXBinding;
        ResourceBinding.VKBinding = R.VKBinding;
        ResourceBinding.HeapIndex = R.HeapIndex;
        ResourceBinding.HasCounter = R.HasCounter;
        ResourceBinding.DescriptorCount = R.getArraySize();
        Layout.ResourceBindings.push_back(ResourceBinding);
      }
      BindingsDesc.DescriptorSetDescs.push_back(Layout);
    }
    for (const auto &PCB : P.PushConstants) {
      PushConstantsRange Range = {};
      Range.OffsetInBytes = 0;
      Range.SizeInBytes = PCB.size();
      BindingsDesc.PushConstantRanges.push_back(Range);
    }

    State.HeapLayout = computeDescriptorHeapLayout(BindingsDesc);
    if (!State.HeapLayout.empty()) {
      if (!HasDescriptorIndexing)
        return llvm::createStringError(
            std::errc::not_supported,
            "Directly indexed resources require the runtimeDescriptorArray and "
            "descriptorBindingPartiallyBound features of Vulkan 1.2.");
      if (State.HeapLayout.needsMutableDescriptorType() &&
          !HasMutableDescriptorType)
        return llvm::createStringError(
            std::errc::not_supported,
            "Reading more than one resource type from ResourceDescriptorHeap "
            "requires the %s extension.",
            VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME);
    }

    if (P.isCompute()) {
      // This is an arbitrary distinction that we could alter in the future.
      if (P.Shaders.size() != 1 || P.Shaders[0].Stage != Stages::Compute)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Compute pipeline must have exactly one compute shader.");

      ShaderContainer CS = {};
      CS.EntryPoint = P.Shaders[0].Entry;
      CS.Shader = P.Shaders[0].Shader.get();
      CS.SpecializationConstants = P.Shaders[0].SpecializationConstants;
      if (CS.Shader == nullptr) {
        llvm::outs() << "CS is null :(\n";
        llvm::outs() << "Shader count: " << P.Shaders.size() << "\n";
      }
      assert(CS.Shader != nullptr);

      auto PipelineStateOrErr =
          createPipelineCs("Compute Pipeline State", BindingsDesc, CS);
      if (!PipelineStateOrErr)
        return PipelineStateOrErr.takeError();
      State.Pipeline = std::move(*PipelineStateOrErr);
      llvm::outs() << "Compute Pipeline created.\n";
    } else if (P.isRaster()) {
      ColorAttachmentFormatDesc ColorAttachment = {};
      ColorAttachment.Fmt = State.RenderTarget->getDesc().Fmt;
      ColorAttachment.Load = LoadAction::Clear;
      ColorAttachment.Store = StoreAction::Store;

      DepthStencilAttachmentFormatDesc DSAttachment = {};
      DSAttachment.Fmt = State.DepthStencil->getDesc().Fmt;
      DSAttachment.DepthLoad = LoadAction::Clear;
      DSAttachment.DepthStore = StoreAction::Store;
      DSAttachment.StencilLoad = P.Stencil && P.Stencil->Enabled
                                     ? LoadAction::Clear
                                     : LoadAction::DontCare;
      DSAttachment.StencilStore = StoreAction::DontCare;

      RenderPassDesc PassDesc;
      PassDesc.SampleCount = P.Bindings.SampleCount;
      PassDesc.ColorAttachments.push_back(ColorAttachment);
      PassDesc.DepthStencil = DSAttachment;

      auto RenderPassOrErr = createRenderPass(PassDesc);
      if (!RenderPassOrErr)
        return RenderPassOrErr.takeError();
      State.RenderPass = std::move(*RenderPassOrErr);
      llvm::outs() << "Render pass created.\n";

      if (P.isTraditionalRaster()) {
        TraditionalRasterPipelineCreateDesc PipelineDesc = {};
        PipelineDesc.Topology = P.Bindings.Topology;
        PipelineDesc.ShadingRate = P.ShadingRate;
        PipelineDesc.Stencil = P.Stencil.value_or(StencilState{});
        PipelineDesc.PatchControlPoints = P.Bindings.PatchControlPoints;
        PipelineDesc.DSFormat = Format::D32FloatS8Uint;
        PipelineDesc.ViewportCount = P.Bindings.getViewportCount();
        PipelineDesc.SampleCount = P.Bindings.SampleCount;
        for (auto &Shader : P.Shaders) {
          ShaderContainer SC = {};
          SC.EntryPoint = Shader.Entry;
          SC.Shader = Shader.Shader.get();
          SC.SpecializationConstants = Shader.SpecializationConstants;
          PipelineDesc.setShader(Shader.Stage, std::move(SC));
        }

        // Create the input layout based on the vertex attributes.
        for (auto &Attr : P.Bindings.VertexAttributes) {
          auto FormatOrErr = toFormat(Attr.Format, Attr.Channels);
          if (!FormatOrErr)
            return FormatOrErr.takeError();

          InputLayoutDesc Layout = {};
          Layout.Name = Attr.Name;
          Layout.Fmt = *FormatOrErr;
          Layout.OffsetInBytes = Attr.Offset;
          PipelineDesc.InputLayout.push_back(Layout);
        }

        auto FormatOrErr = toFormat(P.Bindings.RTargetBufferPtr->Format,
                                    P.Bindings.RTargetBufferPtr->Channels);
        if (!FormatOrErr)
          return FormatOrErr.takeError();
        PipelineDesc.RTFormats.push_back(*FormatOrErr);

        auto PipelineStateOrErr = createTraditionalRasterPipeline(
            "Graphics Pipeline State", BindingsDesc, PipelineDesc);
        if (!PipelineStateOrErr)
          return PipelineStateOrErr.takeError();
        State.Pipeline = std::move(*PipelineStateOrErr);
        llvm::outs() << "Graphics Pipeline created.\n";
      } else if (P.isMeshShaderRaster()) {
        MeshShaderRasterPipelineCreateDesc PipelineDesc = {};
        PipelineDesc.Topology = P.Bindings.Topology;
        PipelineDesc.ShadingRate = P.ShadingRate;
        PipelineDesc.Stencil = P.Stencil.value_or(StencilState{});
        PipelineDesc.DSFormat = Format::D32FloatS8Uint;
        PipelineDesc.ViewportCount = P.Bindings.getViewportCount();
        PipelineDesc.SampleCount = P.Bindings.SampleCount;
        for (auto &Shader : P.Shaders) {
          ShaderContainer SC = {};
          SC.EntryPoint = Shader.Entry;
          SC.Shader = Shader.Shader.get();
          PipelineDesc.setShader(Shader.Stage, std::move(SC));
        }

        auto FormatOrErr = toFormat(P.Bindings.RTargetBufferPtr->Format,
                                    P.Bindings.RTargetBufferPtr->Channels);
        if (!FormatOrErr)
          return FormatOrErr.takeError();
        PipelineDesc.RTFormats.push_back(*FormatOrErr);

        auto PipelineStateOrErr = createMeshShaderRasterPipeline(
            "Mesh Shader Pipeline State", BindingsDesc, PipelineDesc);
        if (!PipelineStateOrErr)
          return PipelineStateOrErr.takeError();
        State.Pipeline = std::move(*PipelineStateOrErr);
        llvm::outs() << "Mesh Shader Pipeline created.\n";
      }
    } else if (P.isRayTracing()) {
      if (P.Shaders.empty() || !P.SBT || !P.RTConfig)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "RayTracing pipeline requires Shaders, "
            "ShaderBindingTable, and RayTracingPipelineConfig.");

      RayTracingPipelineCreateDesc RTDesc{};
      // All RT shader entries share the single DXIL library blob loaded by
      // the offloader. validatePipelineKind already enforced ≥1 RayGen and
      // rejected mixing RT with compute/vertex/mesh stages.
      RTDesc.Library = P.Shaders.front().Shader.get();
      RTDesc.HitGroups = P.HitGroups;
      RTDesc.Config = *P.RTConfig;
      RTDesc.Shaders.reserve(P.Shaders.size());
      for (const auto &Sh : P.Shaders)
        RTDesc.Shaders.push_back({Sh.Stage, Sh.Entry});

      auto PSOOrErr =
          createPipelineRT("RayTracing Pipeline State", BindingsDesc, RTDesc);
      if (!PSOOrErr)
        return PSOOrErr.takeError();
      State.Pipeline = std::move(*PSOOrErr);
      llvm::outs() << "RayTracing Pipeline created.\n";

      auto SBTOrErr = createShaderBindingTable(*State.Pipeline, *P.SBT);
      if (!SBTOrErr)
        return SBTOrErr.takeError();
      State.SBT = std::move(*SBTOrErr);
      llvm::outs() << "Shader Binding Table created.\n";
    } else {
      return llvm::createStringError(
          "Pipeline was neither Compute nor Traditional Raster");
    }

    llvm::outs() << "Memory buffers created.\n";
    // No explicit wait: the next submit's GPU-side timeline semaphore
    // dependency ensures the copy completes before the dispatch runs.
    auto CopyResult = [&] {
      const llvm::TimeTraceScope Scope("SubmitUploads", "Vulkan");
      return GraphicsQueue.submit(std::move(State.CB));
    }();
    if (!CopyResult)
      return CopyResult.takeError();
    llvm::outs() << "Executed copy command buffer.\n";
    auto DispatchCBOrErr = VulkanCommandBuffer::create(
        Device, GraphicsQueue.QueueFamilyIdx, CmdBeginDebugUtilsLabel,
        CmdEndDebugUtilsLabel, CmdInsertDebugUtilsLabel, MeshShaderFns);
    if (!DispatchCBOrErr)
      return DispatchCBOrErr.takeError();
    State.CB = std::move(*DispatchCBOrErr);
    State.CB->Dev = this;
    llvm::outs() << "Execute command buffer created.\n";
    if (auto Err = createDescriptorPool(P, State))
      return Err;
    llvm::outs() << "Descriptor pool created.\n";
    if (auto Err = createDescriptorSets(P, State))
      return Err;
    llvm::outs() << "Descriptor sets created.\n";
    if (auto Err = createTimestampQueries(State.CB->CmdBuffer))
      return Err;
    if (auto Err = createCommands(P, State))
      return Err;
    llvm::outs() << "Commands created.\n";
    auto DispatchResult = [&] {
      const llvm::TimeTraceScope Scope("SubmitExecution", "Vulkan");
      return GraphicsQueue.submit(std::move(State.CB));
    }();
    if (!DispatchResult)
      return DispatchResult.takeError();
    llvm::outs() << "Executed compute command buffer.\n";
    if (auto Err = DispatchResult->waitForCompletion())
      return Err;
    if (auto Err = readTimestamps())
      return Err;
    if (auto Err = readBackData(P, State))
      return Err;
    llvm::outs() << "Compute pipeline created.\n";

    return llvm::Error::success();
  }
};

} // namespace

llvm::Expected<std::unique_ptr<offloadtest::ComputeEncoder>>
VulkanCommandBuffer::createComputeEncoder() {
  auto Enc = std::make_unique<VKComputeEncoder>(*this);
  Enc->pushDebugGroup("ComputeEncoder");
  return Enc;
}

llvm::Expected<std::unique_ptr<offloadtest::RenderEncoder>>
VulkanCommandBuffer::createRenderEncoder(
    const offloadtest::RenderPassBeginDesc &Desc) {
  // The pass carries the VkRenderPass and the format / load / store policy.
  // The begin desc supplies the textures that get bound for this encoder.
  if (!Desc.Pass)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "RenderPassBeginDesc is missing its RenderPass.");
  auto &VKPass = llvm::cast<VulkanRenderPass>(*Desc.Pass);
  const offloadtest::RenderPassDesc &PassDesc = VKPass.Desc;
  uint32_t Width = 0, Height = 0;
  if (auto Err = validateRenderPassBeginDesc(PassDesc, Desc, &Width, &Height))
    return Err;

  llvm::SmallVector<VkImageView, 9> Views;
  llvm::SmallVector<VkClearValue, 9> ClearValues;

  for (size_t I = 0; I < Desc.ColorAttachments.size(); ++I) {
    auto &Tex = llvm::cast<VulkanTexture>(*Desc.ColorAttachments[I]);
    if (Tex.View == VK_NULL_HANDLE)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "Color attachment texture has no image view.");
    Views.push_back(Tex.View);

    VkClearValue CV = {};
    if (PassDesc.ColorAttachments[I].Load == offloadtest::LoadAction::Clear) {
      if (!Tex.Desc.OptimizedClearValue)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "LoadAction::Clear requires the render target to have been "
            "created with an OptimizedClearValue.");
      const auto *ColorCV =
          std::get_if<ClearColor>(&*Tex.Desc.OptimizedClearValue);
      assert(ColorCV &&
             "RenderTarget OptimizedClearValue must be a ClearColor");
      CV.color = {{ColorCV->R, ColorCV->G, ColorCV->B, ColorCV->A}};
    }
    ClearValues.push_back(CV);
  }

  if (Desc.DepthStencil) {
    auto &Tex = llvm::cast<VulkanTexture>(*Desc.DepthStencil);
    if (Tex.View == VK_NULL_HANDLE)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "Depth-stencil attachment texture has no image view.");
    Views.push_back(Tex.View);

    const auto &DS = *PassDesc.DepthStencil;
    VkClearValue CV = {};
    if (DS.DepthLoad == offloadtest::LoadAction::Clear ||
        DS.StencilLoad == offloadtest::LoadAction::Clear) {
      if (!Tex.Desc.OptimizedClearValue)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "LoadAction::Clear requires the depth-stencil texture to have "
            "been created with an OptimizedClearValue.");
      const auto *DepthCV =
          std::get_if<ClearDepthStencil>(&*Tex.Desc.OptimizedClearValue);
      assert(DepthCV &&
             "DepthStencil OptimizedClearValue must be a ClearDepthStencil");
      CV.depthStencil = {DepthCV->Depth, DepthCV->Stencil};
    }
    ClearValues.push_back(CV);
  }

  for (size_t I = 0; I < Desc.ColorAttachments.size(); ++I) {
    auto &Tex = llvm::cast<VulkanTexture>(*Desc.ColorAttachments[I]);
    if (PassDesc.ColorAttachments[I].Load == LoadAction::Load) {
      this->addImageTransition(
          this->PendingSrcAccess, /*SrcAccessMask*/
          VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, /*DstAccessMask*/
          Tex.preferredLayoutOrUndefined(),         /*OldLayout*/
          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, /*NewLayout*/
          Tex);
    }
  }

  if (Desc.DepthStencil) {
    auto &Tex = llvm::cast<VulkanTexture>(*Desc.DepthStencil);

    if (PassDesc.DepthStencil->DepthLoad == LoadAction::Load ||
        PassDesc.DepthStencil->StencilLoad == LoadAction::Load) {
      this->addImageTransition(
          this->PendingSrcAccess, /*SrcAccessMask*/
          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, /*DstAccessMask*/
          Tex.preferredLayoutOrUndefined(),                 /*OldLayout*/
          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, /*NewLayout*/
          Tex);
    }
  }

  VkFramebufferCreateInfo FBCI = {};
  FBCI.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
  FBCI.renderPass = VKPass.Handle;
  FBCI.attachmentCount = static_cast<uint32_t>(Views.size());
  FBCI.pAttachments = Views.data();
  FBCI.width = Width;
  FBCI.height = Height;
  FBCI.layers = 1;

  VkFramebuffer Framebuffer = VK_NULL_HANDLE;
  if (auto Err =
          VK::toError(vkCreateFramebuffer(Device, &FBCI, nullptr, &Framebuffer),
                      "Failed to create framebuffer for RenderEncoder."))
    return Err;

  // The framebuffer must outlive this encoder and remain valid through GPU
  // execution; the command buffer destroys it on teardown. The render pass
  // is owned by the user-supplied VulkanRenderPass.
  OwnedFramebuffers.push_back(Framebuffer);

  VkRenderPassBeginInfo BeginInfo = {};
  BeginInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  BeginInfo.renderPass = VKPass.Handle;
  BeginInfo.framebuffer = Framebuffer;
  BeginInfo.renderArea.extent.width = Width;
  BeginInfo.renderArea.extent.height = Height;
  BeginInfo.clearValueCount = static_cast<uint32_t>(ClearValues.size());
  BeginInfo.pClearValues = ClearValues.data();

  this->flushBarrier();

  vkCmdBeginRenderPass(CmdBuffer, &BeginInfo, VK_SUBPASS_CONTENTS_INLINE);

  return std::make_unique<VulkanRenderEncoder>(*this, Desc);
}

llvm::Error VKComputeEncoder::batchBuildAS(llvm::ArrayRef<ASBuildItem> Items) {
  if (Items.empty())
    return llvm::Error::success();
  if (!CB.Dev || !CB.Dev->AS.CmdBuild)
    return llvm::createStringError(
        std::errc::not_supported,
        "Ray tracing not supported on this command buffer's device.");
  VulkanDevice *Dev = CB.Dev;

  // Pre-call barrier: ensure prior writes complete before AS-build reads
  // (vertex/index/instance input buffers and, for TLAS, sibling BLASes built
  // in a previous batchBuildAS() call). Including the READ bit is what makes a
  // back-to-back BLAS-then-TLAS sequence safe: the second call's barrier
  // flushes AS-build-write from the first into AS-build-read.
  addDstBarrier(VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                    VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

  const size_t N = Items.size();
  // Per-item arrays must outlive the AS.CmdBuild() call.
  llvm::SmallVector<llvm::SmallVector<VkAccelerationStructureGeometryKHR>>
      Geoms(N);
  llvm::SmallVector<llvm::SmallVector<VkAccelerationStructureBuildRangeInfoKHR>>
      Ranges(N);
  llvm::SmallVector<VkAccelerationStructureBuildGeometryInfoKHR> BuildInfos(N);
  llvm::SmallVector<const VkAccelerationStructureBuildRangeInfoKHR *> RangePtrs(
      N);

  for (size_t I = 0; I < N; ++I) {
    const auto &Item = Items[I];

    auto &BI = BuildInfos[I];
    BI.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    BI.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

    uint64_t ScratchSize = 0;
    if (const auto *BLAS = llvm::dyn_cast<const BLASBuildRequest *>(Item)) {
      auto *VkAS = llvm::cast<VulkanAccelerationStructure>(BLAS->AS);
      BI.dstAccelerationStructure = VkAS->AccelStruct;
      BI.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

      if (const auto *Tris =
              std::get_if<llvm::SmallVector<TriangleGeometryDesc>>(
                  &BLAS->Geometry)) {
        Geoms[I].reserve(Tris->size());
        Ranges[I].reserve(Tris->size());
        for (const auto &T : *Tris) {
          VkAccelerationStructureGeometryKHR G = {};
          G.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
          G.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
          if (T.Opaque)
            G.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
          auto &Tri = G.geometry.triangles;
          Tri.sType =
              VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
          auto *VB = llvm::cast<VulkanBuffer>(T.VertexBuffer);
          Tri.vertexFormat = getVulkanFormat(T.VertexFormat);
          Tri.vertexData.deviceAddress =
              VB->getDeviceAddress() + T.VertexBufferOffset;
          Tri.vertexStride = T.VertexStride;
          Tri.maxVertex = T.VertexCount - 1;
          if (T.IndexBuffer) {
            auto *IB = llvm::cast<VulkanBuffer>(T.IndexBuffer);
            Tri.indexType = getVulkanIndexType(T.IdxFormat);
            Tri.indexData.deviceAddress =
                IB->getDeviceAddress() + T.IndexBufferOffset;
          } else {
            Tri.indexType = VK_INDEX_TYPE_NONE_KHR;
          }
          if (T.Transform) {
            const BufferCreateDesc XformDesc = BufferCreateDesc::uploadBuffer();
            auto XformOrErr = offloadtest::createBufferWithData(
                *Dev, "AS-Geom-Transform", XformDesc, T.Transform->data(),
                T.Transform->size() * sizeof(float), nullptr, nullptr);
            if (!XformOrErr)
              return XformOrErr.takeError();
            auto *XformBuf = llvm::cast<VulkanBuffer>(XformOrErr->get());
            Tri.transformData.deviceAddress = XformBuf->getDeviceAddress();
            CB.KeepAliveOwned.push_back(std::move(*XformOrErr));
          }
          Geoms[I].push_back(G);

          VkAccelerationStructureBuildRangeInfoKHR R = {};
          R.primitiveCount =
              T.IndexBuffer ? T.IndexCount / 3 : T.VertexCount / 3;
          Ranges[I].push_back(R);
        }
      } else {
        const auto &AABBs =
            std::get<llvm::SmallVector<AABBGeometryDesc>>(BLAS->Geometry);
        Geoms[I].reserve(AABBs.size());
        Ranges[I].reserve(AABBs.size());
        for (const auto &A : AABBs) {
          VkAccelerationStructureGeometryKHR G = {};
          G.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
          G.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
          if (A.Opaque)
            G.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
          auto &Ab = G.geometry.aabbs;
          Ab.sType =
              VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
          Ab.stride = A.AABBStride;
          auto *AB = llvm::cast<VulkanBuffer>(A.AABBBuffer);
          Ab.data.deviceAddress = AB->getDeviceAddress() + A.AABBBufferOffset;
          Geoms[I].push_back(G);

          VkAccelerationStructureBuildRangeInfoKHR R = {};
          R.primitiveCount = A.AABBCount;
          Ranges[I].push_back(R);
        }
      }

      BI.geometryCount = Geoms[I].size();
      BI.pGeometries = Geoms[I].data();
      ScratchSize = BLAS->AS->getSizes().ScratchDataSizeInBytes;
    } else {
      const auto *TLAS = llvm::cast<const TLASBuildRequest *>(Item);
      auto *VkAS = llvm::cast<VulkanAccelerationStructure>(TLAS->AS);
      BI.dstAccelerationStructure = VkAS->AccelStruct;
      BI.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

      // Serialize instances into the Vulkan-native struct.
      llvm::SmallVector<VkAccelerationStructureInstanceKHR> Native;
      Native.reserve(TLAS->Instances.size());
      for (const auto &Inst : TLAS->Instances) {
        VkAccelerationStructureInstanceKHR NI = {};
        static_assert(sizeof(NI.transform.matrix) == sizeof(Inst.Transform),
                      "Transform layout mismatch");
        memcpy(&NI.transform.matrix, Inst.Transform, sizeof(Inst.Transform));
        NI.instanceCustomIndex = Inst.InstanceID & 0xFFFFFFu;
        NI.mask = Inst.InstanceMask;
        NI.instanceShaderBindingTableRecordOffset =
            Inst.InstanceContributionToHitGroupIndex & 0xFFFFFFu;
        // Bits in AccelerationStructureInstanceFlags match
        // VkGeometryInstanceFlagBitsKHR by design.
        NI.flags = static_cast<VkGeometryInstanceFlagsKHR>(Inst.Flags);
        auto *BLASPtr = llvm::cast<VulkanAccelerationStructure>(Inst.BLAS);
        NI.accelerationStructureReference = BLASPtr->getDeviceAddress();
        Native.push_back(NI);
      }
      const size_t Bytes =
          Native.size() * sizeof(VkAccelerationStructureInstanceKHR);

      // Upload the instance array. Storage + CpuToGpu now carries device
      // address and AS-build-input flags (because RT is supported).
      const BufferCreateDesc Desc = BufferCreateDesc::uploadBuffer();
      auto InstBufOrErr = offloadtest::createBufferWithData(
          *Dev, "TLAS-Instances", Desc, Native.data(), Bytes, nullptr, nullptr);
      if (!InstBufOrErr)
        return InstBufOrErr.takeError();
      auto *VkInstBuf = llvm::cast<VulkanBuffer>(InstBufOrErr->get());

      VkAccelerationStructureGeometryKHR G = {};
      G.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      G.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
      auto &Inst = G.geometry.instances;
      Inst.sType =
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
      Inst.arrayOfPointers = VK_FALSE;
      Inst.data.deviceAddress = VkInstBuf->getDeviceAddress();
      Geoms[I].push_back(G);

      VkAccelerationStructureBuildRangeInfoKHR R = {};
      R.primitiveCount = static_cast<uint32_t>(TLAS->Instances.size());
      Ranges[I].push_back(R);

      BI.geometryCount = 1;
      BI.pGeometries = Geoms[I].data();
      ScratchSize = TLAS->AS->getSizes().ScratchDataSizeInBytes;

      // Keep the instance buffer alive across submission.
      CB.KeepAliveOwned.push_back(std::move(*InstBufOrErr));
    }

    const BufferCreateDesc ScratchDesc = BufferCreateDesc::scratchBuffer();
    auto ScratchOrErr =
        Dev->createBuffer("AS-Scratch", ScratchDesc, ScratchSize);
    if (!ScratchOrErr)
      return ScratchOrErr.takeError();
    auto *VkScratchBuf = llvm::cast<VulkanBuffer>(ScratchOrErr->get());
    BI.scratchData.deviceAddress = VkScratchBuf->getDeviceAddress();
    CB.KeepAliveOwned.push_back(std::move(*ScratchOrErr));

    RangePtrs[I] = Ranges[I].data();
  }

  insertDebugSignpost(
      llvm::formatv("BuildAccelerationStructures x{0}", N).str());
  Dev->AS.CmdBuild(CB.CmdBuffer, static_cast<uint32_t>(N), BuildInfos.data(),
                   RangePtrs.data());
  return llvm::Error::success();
}

// === Ray tracing pipeline + SBT + DispatchRays ============================

llvm::Expected<std::unique_ptr<PipelineState>>
VulkanDevice::createPipelineRT(llvm::StringRef Name, const BindingsDesc &BD,
                               const RayTracingPipelineCreateDesc &Desc) {
  const llvm::TimeTraceScope Scope("CreatePipeline", "Vulkan ray tracing");
  if (!HasRTPipelineSupport)
    return llvm::createStringError(
        std::errc::not_supported,
        "Device does not support VK_KHR_ray_tracing_pipeline");
  if (!Desc.Library)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "RayTracingPipelineCreateDesc.Library is "
                                   "null — backend needs a DXIL/SPIR-V blob.");

  // Single shader module backs every RT entry point — the DXIL library
  // compiles to one SPIR-V module with multiple OpEntryPoints.
  auto ModOrErr = createShaderModule(Desc.Library, "raytracing library");
  if (!ModOrErr)
    return ModOrErr.takeError();
  VkShaderModule Module = *ModOrErr;
  auto ModuleCleanup =
      llvm::scope_exit([&] { vkDestroyShaderModule(Device, Module, nullptr); });

  // Pipeline layout: every RT stage may consume any binding from the global
  // descriptor sets (mirrors a DX12 global root signature).
  const VkShaderStageFlags AllRTStages =
      VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
      VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  llvm::SmallVector<VkDescriptorSetLayout> SetLayouts;
  VkPipelineLayout Layout = VK_NULL_HANDLE;
  if (auto Err = createPipelineLayout(BD, AllRTStages, SetLayouts, Layout))
    return Err;
  auto LayoutCleanup = llvm::scope_exit([&] {
    if (Layout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(Device, Layout, nullptr);
    for (auto *L : SetLayouts)
      vkDestroyDescriptorSetLayout(Device, L, nullptr);
  });

  llvm::SmallVector<VkPipelineShaderStageCreateInfo> StageCIs;
  StageCIs.reserve(Desc.Shaders.size());
  llvm::StringMap<uint32_t> EntryToStageIdx;
  for (const auto &Sh : Desc.Shaders) {
    VkPipelineShaderStageCreateInfo CI{};
    CI.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    CI.stage = getShaderStageFlag(Sh.Stage);
    CI.module = Module;
    CI.pName = Sh.EntryPoint.c_str();
    EntryToStageIdx[Sh.EntryPoint] = static_cast<uint32_t>(StageCIs.size());
    StageCIs.push_back(CI);
  }

  llvm::SmallVector<VkRayTracingShaderGroupCreateInfoKHR> Groups;
  llvm::StringMap<uint32_t> NameToGroup;
  auto AddGeneralGroup = [&](llvm::StringRef Key, uint32_t StageIdx) {
    VkRayTracingShaderGroupCreateInfoKHR G{};
    G.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    G.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    G.generalShader = StageIdx;
    G.closestHitShader = VK_SHADER_UNUSED_KHR;
    G.anyHitShader = VK_SHADER_UNUSED_KHR;
    G.intersectionShader = VK_SHADER_UNUSED_KHR;
    NameToGroup[Key] = static_cast<uint32_t>(Groups.size());
    Groups.push_back(G);
  };

  uint32_t NumRG = 0, NumMS = 0, NumHG = 0, NumCL = 0;
  for (const auto &Sh : Desc.Shaders)
    if (Sh.Stage == Stages::RayGeneration) {
      AddGeneralGroup(Sh.EntryPoint, EntryToStageIdx[Sh.EntryPoint]);
      ++NumRG;
    }
  for (const auto &Sh : Desc.Shaders)
    if (Sh.Stage == Stages::Miss) {
      AddGeneralGroup(Sh.EntryPoint, EntryToStageIdx[Sh.EntryPoint]);
      ++NumMS;
    }
  for (const auto &HG : Desc.HitGroups) {
    VkRayTracingShaderGroupCreateInfoKHR G{};
    G.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    G.type = getRTGroupType(HG.Type);
    G.generalShader = VK_SHADER_UNUSED_KHR;
    auto FindIdx = [&](const std::string &Entry) -> uint32_t {
      auto It = EntryToStageIdx.find(Entry);
      return It == EntryToStageIdx.end() ? VK_SHADER_UNUSED_KHR : It->second;
    };
    G.closestHitShader = FindIdx(HG.ClosestHit);
    G.anyHitShader = HG.AnyHit ? FindIdx(*HG.AnyHit) : VK_SHADER_UNUSED_KHR;
    G.intersectionShader =
        HG.Intersection ? FindIdx(*HG.Intersection) : VK_SHADER_UNUSED_KHR;
    NameToGroup[HG.Name] = static_cast<uint32_t>(Groups.size());
    Groups.push_back(G);
    ++NumHG;
  }
  for (const auto &Sh : Desc.Shaders)
    if (Sh.Stage == Stages::Callable) {
      AddGeneralGroup(Sh.EntryPoint, EntryToStageIdx[Sh.EntryPoint]);
      ++NumCL;
    }

  VkRayTracingPipelineCreateInfoKHR PipelineCI{};
  PipelineCI.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
  PipelineCI.stageCount = static_cast<uint32_t>(StageCIs.size());
  PipelineCI.pStages = StageCIs.data();
  PipelineCI.groupCount = static_cast<uint32_t>(Groups.size());
  PipelineCI.pGroups = Groups.data();
  PipelineCI.maxPipelineRayRecursionDepth = Desc.Config.MaxTraceRecursionDepth;
  PipelineCI.layout = Layout;

  VkPipeline Pipeline = VK_NULL_HANDLE;
  if (auto Err =
          VK::toError(RT.CreatePipelines(Device, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                         1, &PipelineCI, nullptr, &Pipeline),
                      "Failed to create ray tracing pipeline."))
    return Err;

  auto State = std::make_unique<VKRayTracingPipelineState>(
      Name, Device, Pipeline, Layout, std::move(SetLayouts));
  State->ShaderGroupIndices = std::move(NameToGroup);
  State->NumRaygenGroups = NumRG;
  State->NumMissGroups = NumMS;
  State->NumHitGroups = NumHG;
  State->NumCallableGroups = NumCL;
  // Ownership transferred — disable cleanup.
  Layout = VK_NULL_HANDLE;
  SetLayouts.clear();
  return State;
}

llvm::Expected<std::unique_ptr<ShaderBindingTable>>
VulkanDevice::createShaderBindingTable(const PipelineState &PSO,
                                       const ShaderBindingTableDesc &Desc) {
  const llvm::TimeTraceScope Scope("PrepareCommands",
                                   "Vulkan shader binding table");
  if (!HasRTPipelineSupport)
    return llvm::createStringError(
        std::errc::not_supported,
        "Device does not support VK_KHR_ray_tracing_pipeline");
  if (!llvm::isa<VKRayTracingPipelineState>(&PSO))
    return llvm::createStringError(
        std::errc::invalid_argument,
        "createShaderBindingTable requires a RayTracing PipelineState");
  const auto &VKPSO = llvm::cast<VKRayTracingPipelineState>(PSO);

  const uint32_t HandleSize = RTPipelineProps.shaderGroupHandleSize;
  const SBTLayout Layout =
      computeSBTLayout(HandleSize, RTPipelineProps.shaderGroupHandleAlignment,
                       RTPipelineProps.shaderGroupBaseAlignment, Desc);
  const VkDeviceSize TotalSize = Layout.TotalSize;
  // Vulkan dispatches a single raygen per vkCmdTraceRaysKHR; the descriptor
  // only carries one raygen entry, so its region holds exactly one record.
  const llvm::ArrayRef<SBTEntry> RGEntries(&Desc.RayGen, 1);

  // Pull all shader group handles at once. Vulkan returns them in pipeline
  // order matching the order groups were given to vkCreateRayTracingPipelines.
  llvm::SmallVector<uint8_t> AllHandles(VKPSO.totalGroupCount() * HandleSize);
  if (auto Err = VK::toError(
          RT.GetGroupHandles(Device, VKPSO.Pipeline, 0, VKPSO.totalGroupCount(),
                             AllHandles.size(), AllHandles.data()),
          "vkGetRayTracingShaderGroupHandlesKHR failed."))
    return Err;

  // Allocate the SBT in a host-visible coherent buffer (PR2 simplification —
  // a staging-copy to a device-local buffer is a follow-up optimization).
  VkBufferCreateInfo BufInfo{};
  BufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  BufInfo.size = TotalSize;
  BufInfo.usage = VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  BufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer Buffer = VK_NULL_HANDLE;
  if (auto Err = VK::toError(vkCreateBuffer(Device, &BufInfo, nullptr, &Buffer),
                             "Failed to create SBT buffer."))
    return Err;

  VkMemoryRequirements MemReqs;
  vkGetBufferMemoryRequirements(Device, Buffer, &MemReqs);
  VkMemoryAllocateFlagsInfo AllocFlagsInfo{};
  AllocFlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  AllocFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo AllocInfo{};
  AllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  AllocInfo.pNext = &AllocFlagsInfo;
  AllocInfo.allocationSize = MemReqs.size;
  auto MemIdx = getMemoryIndex(PhysicalDevice, MemReqs.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (!MemIdx) {
    vkDestroyBuffer(Device, Buffer, nullptr);
    return MemIdx.takeError();
  }
  AllocInfo.memoryTypeIndex = *MemIdx;
  VkDeviceMemory Memory = VK_NULL_HANDLE;
  if (auto Err =
          VK::toError(vkAllocateMemory(Device, &AllocInfo, nullptr, &Memory),
                      "Failed to allocate SBT memory.")) {
    vkDestroyBuffer(Device, Buffer, nullptr);
    return Err;
  }
  if (auto Err = VK::toError(vkBindBufferMemory(Device, Buffer, Memory, 0),
                             "Failed to bind SBT memory.")) {
    vkFreeMemory(Device, Memory, nullptr);
    vkDestroyBuffer(Device, Buffer, nullptr);
    return Err;
  }

  void *MappedRaw = nullptr;
  if (auto Err = VK::toError(
          vkMapMemory(Device, Memory, 0, VK_WHOLE_SIZE, 0, &MappedRaw),
          "Failed to map SBT memory.")) {
    vkFreeMemory(Device, Memory, nullptr);
    vkDestroyBuffer(Device, Buffer, nullptr);
    return Err;
  }
  auto *Mapped = static_cast<uint8_t *>(MappedRaw);
  std::memset(Mapped, 0, TotalSize);

  // Resolve each SBT entry's ShaderName → shader-group index, then write
  // [handle][localRootData][pad] into the region at the right offset.
  auto WriteEntries = [&](uint8_t *Region, llvm::ArrayRef<SBTEntry> Entries,
                          uint32_t Stride) -> llvm::Error {
    for (size_t I = 0; I < Entries.size(); ++I) {
      const auto &E = Entries[I];
      auto It = VKPSO.ShaderGroupIndices.find(E.ShaderName);
      if (It == VKPSO.ShaderGroupIndices.end())
        return llvm::createStringError(
            std::errc::invalid_argument,
            "SBT references unknown shader/hit-group name: '%s'",
            E.ShaderName.c_str());
      uint8_t *Dst = Region + I * Stride;
      std::memcpy(Dst, AllHandles.data() + It->second * HandleSize, HandleSize);
      if (!E.LocalRootData.empty())
        std::memcpy(Dst + HandleSize, E.LocalRootData.data(),
                    E.LocalRootData.size());
    }
    return llvm::Error::success();
  };

  auto WriteRegion = [&](const SBTRegionLayout &R,
                         llvm::ArrayRef<SBTEntry> Entries) -> llvm::Error {
    return WriteEntries(Mapped + R.Offset, Entries, R.Stride);
  };
  auto CleanupAndReturn = [&](llvm::Error Err) {
    vkUnmapMemory(Device, Memory);
    vkFreeMemory(Device, Memory, nullptr);
    vkDestroyBuffer(Device, Buffer, nullptr);
    return Err;
  };
  if (auto Err = WriteRegion(Layout.RayGen, RGEntries))
    return CleanupAndReturn(std::move(Err));
  if (auto Err = WriteRegion(Layout.Miss, Desc.Miss))
    return CleanupAndReturn(std::move(Err));
  if (auto Err = WriteRegion(Layout.HitGroup, Desc.HitGroup))
    return CleanupAndReturn(std::move(Err));
  if (auto Err = WriteRegion(Layout.Callable, Desc.Callable))
    return CleanupAndReturn(std::move(Err));
  vkUnmapMemory(Device, Memory);

  VkBufferDeviceAddressInfo AddrInfo{};
  AddrInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  AddrInfo.buffer = Buffer;
  const VkDeviceAddress Base = vkGetBufferDeviceAddress(Device, &AddrInfo);

  // VkStridedDeviceAddressRegionKHR uses a zero deviceAddress to signal an
  // empty region — matching what the SBT layout helper records as Size == 0.
  auto MakeRegion = [&](const SBTRegionLayout &R) {
    return VkStridedDeviceAddressRegionKHR{R.Size ? Base + R.Offset : 0,
                                           R.Stride, R.Size};
  };
  const VkStridedDeviceAddressRegionKHR RG = MakeRegion(Layout.RayGen);
  const VkStridedDeviceAddressRegionKHR MS = MakeRegion(Layout.Miss);
  const VkStridedDeviceAddressRegionKHR HG = MakeRegion(Layout.HitGroup);
  const VkStridedDeviceAddressRegionKHR CL = MakeRegion(Layout.Callable);
  return std::make_unique<VKShaderBindingTable>(Device, Buffer, Memory, RG, MS,
                                                HG, CL);
}

llvm::Error VKComputeEncoder::dispatchRays(const PipelineState &PSO,
                                           const ShaderBindingTable &SBT,
                                           uint32_t Width, uint32_t Height,
                                           uint32_t Depth) {
  if (!CB.Dev || !CB.Dev->RT.CmdTraceRays)
    return llvm::createStringError(
        std::errc::not_supported,
        "vkCmdTraceRaysKHR entry point not loaded on this device.");
  if (!llvm::isa<VKRayTracingPipelineState>(&PSO))
    return llvm::createStringError(
        std::errc::invalid_argument,
        "dispatchRays requires a RayTracing PipelineState.");
  if (!llvm::isa<VKShaderBindingTable>(&SBT))
    return llvm::createStringError(
        std::errc::invalid_argument,
        "dispatchRays requires a Vulkan ShaderBindingTable.");
  const auto &VKPSO = llvm::cast<VKRayTracingPipelineState>(PSO);
  const auto &VKSBT = llvm::cast<VKShaderBindingTable>(SBT);

  // Outgoing access from prior pipeline stages must complete before the RT
  // pipeline reads the AS, SBT, and bound resources.
  addDstBarrier(VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

  insertDebugSignpost(
      llvm::formatv("TraceRays {0}x{1}x{2}", Width, Height, Depth).str());
  vkCmdBindPipeline(CB.CmdBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                    VKPSO.Pipeline);
  CB.Dev->RT.CmdTraceRays(CB.CmdBuffer, &VKSBT.RaygenRegion, &VKSBT.MissRegion,
                          &VKSBT.HitRegion, &VKSBT.CallableRegion, Width,
                          Height, Depth);
  return llvm::Error::success();
}

llvm::Expected<offloadtest::SubmitResult> VulkanQueue::submit(
    llvm::SmallVector<std::unique_ptr<offloadtest::CommandBuffer>> CBs) {
  const llvm::TimeTraceScope Scope("Submit", "Vulkan");
  // Non-blocking: query how far the GPU has progressed and release
  // command buffers from completed submissions.
  {
    const uint64_t Completed = SubmitFence->getFenceValue();
    llvm::erase_if(InFlightBatches, [Completed](const InFlightBatch &B) {
      return B.FenceValue <= Completed;
    });
  }

  llvm::SmallVector<VkCommandBuffer> CmdBuffers;
  CmdBuffers.reserve(CBs.size());

  // GPU-side wait so that back-to-back submits don't overlap on the GPU.
  // Waiting for a value that is already signaled (including 0) is a no-op.
  const uint64_t WaitValue = FenceCounter;
  const uint64_t SignalValue = ++FenceCounter;
  const VkPipelineStageFlags WaitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

  // Each command buffer defaults to src=HOST, which is only correct for
  // standalone submissions.  Multi-CB batches would need inter-CB barriers.
  if (CBs.size() > 1)
    llvm::errs()
        << "Warning: submitting multiple command buffers in a single batch; "
           "encoder barriers do not account for inter-command-buffer "
           "dependencies.\n";
  for (auto &CB : CBs) {
    auto &VCB = *llvm::cast<VulkanCommandBuffer>(CB.get());
    if (auto Err = VK::toError(vkEndCommandBuffer(VCB.CmdBuffer),
                               "Could not end command buffer."))
      return Err;
    CmdBuffers.push_back(VCB.CmdBuffer);
  }

  VkTimelineSemaphoreSubmitInfo TimelineInfo = {};
  TimelineInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  TimelineInfo.waitSemaphoreValueCount = 1;
  TimelineInfo.pWaitSemaphoreValues = &WaitValue;
  TimelineInfo.signalSemaphoreValueCount = 1;
  TimelineInfo.pSignalSemaphoreValues = &SignalValue;

  VkSubmitInfo SubmitInfo = {};
  SubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.pNext = &TimelineInfo;
  SubmitInfo.waitSemaphoreCount = 1;
  SubmitInfo.pWaitSemaphores = &SubmitFence->Semaphore;
  SubmitInfo.pWaitDstStageMask = &WaitStage;
  SubmitInfo.commandBufferCount = CmdBuffers.size();
  SubmitInfo.pCommandBuffers = CmdBuffers.data();
  SubmitInfo.signalSemaphoreCount = 1;
  SubmitInfo.pSignalSemaphores = &SubmitFence->Semaphore;

  if (auto Err =
          VK::toError(vkQueueSubmit(Queue, 1, &SubmitInfo, VK_NULL_HANDLE),
                      "Failed to submit to queue."))
    return Err;

  // Keep submitted command buffers alive until the GPU is done with them.
  InFlightBatches.push_back({SignalValue, std::move(CBs)});

  return offloadtest::SubmitResult{SubmitFence.get(), SignalValue};
}

llvm::Error offloadtest::initializeVulkanDevices(
    const DeviceConfig Config,
    llvm::SmallVectorImpl<std::unique_ptr<Device>> &Devices) {
  const llvm::TimeTraceScope Scope("InitializeBackend", "Vulkan");
  // Request the highest supported API version
  uint32_t ApiVersion = 0;
  vkEnumerateInstanceVersion(&ApiVersion);

  VkApplicationInfo AppInfo = {};
  AppInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  AppInfo.pApplicationName = "OffloadTest";
  AppInfo.apiVersion = ApiVersion;

  VkInstanceCreateInfo CreateInfo = {};
  CreateInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  CreateInfo.pApplicationInfo = &AppInfo;

  llvm::SmallVector<const char *> EnabledInstanceExtensions;
  llvm::SmallVector<const char *> EnabledLayers;
#if __APPLE__
  // If we build Vulkan support for Apple platforms the VK_KHR_PORTABILITY
  // extension is required, so we can just force this one on. If it fails, the
  // whole device would fail anyways.
  EnabledInstanceExtensions.push_back(
      VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
  CreateInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif

  const llvm::SmallVector<VkLayerProperties, 0> AvailableInstanceLayers =
      queryInstanceLayers();
  if (Config.EnableValidationLayer) {
    const llvm::StringRef ValidationLayer = "VK_LAYER_KHRONOS_validation";
    if (isLayerSupported(AvailableInstanceLayers, ValidationLayer))
      EnabledLayers.push_back(ValidationLayer.data());
  }
  const llvm::SmallVector<VkExtensionProperties, 0> AvailableExtensions =
      queryInstanceExtensions(nullptr);
  bool DebugUtilsEnabled = false;
  if (Config.EnableDebugLayer || Config.EnableValidationLayer) {
    const llvm::StringRef DebugUtilsExtensionName = "VK_EXT_debug_utils";
    if (isExtensionSupported(AvailableExtensions, DebugUtilsExtensionName)) {
      EnabledInstanceExtensions.push_back(DebugUtilsExtensionName.data());
      DebugUtilsEnabled = true;
    }
  }

  CreateInfo.ppEnabledLayerNames = EnabledLayers.data();
  CreateInfo.enabledLayerCount = EnabledLayers.size();
  CreateInfo.ppEnabledExtensionNames = EnabledInstanceExtensions.data();
  CreateInfo.enabledExtensionCount = EnabledInstanceExtensions.size();

  VkInstance Instance = VK_NULL_HANDLE;
  if (auto Err = VK::toError(vkCreateInstance(&CreateInfo, NULL, &Instance),
                             "Failed to create Vulkan instance"))
    return Err;

  VkDebugUtilsMessengerEXT DebugMessenger =
      DebugUtilsEnabled ? registerDebugUtilCallback(Instance) : VK_NULL_HANDLE;

  const std::shared_ptr<VulkanInstance> VulkanInstanceShPtr =
      std::make_shared<VulkanInstance>(Instance, DebugMessenger);

  uint32_t DeviceCount = 0;
  if (auto Err = VK::toError(
          vkEnumeratePhysicalDevices(Instance, &DeviceCount, nullptr),
          "Failed to get device count"))
    return Err;
  std::vector<VkPhysicalDevice> PhysicalDevices(DeviceCount);
  if (auto Err = VK::toError(vkEnumeratePhysicalDevices(Instance, &DeviceCount,
                                                        PhysicalDevices.data()),
                             "Failed to enumerate devices"))
    return Err;

  for (const auto &PDev : PhysicalDevices) {

    auto DeviceOrErr = VulkanDevice::create(VulkanInstanceShPtr, PDev,
                                            AvailableInstanceLayers);
    if (!DeviceOrErr) {
      return DeviceOrErr.takeError();
    }
    Devices.push_back(std::move(*DeviceOrErr));
  }

  return llvm::Error::success();
}
