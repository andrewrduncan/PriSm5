// Headless reference triangle: 64x64 linear R8G8B8A8_UNORM target, fullscreen triangle from gl_VertexIndex.
// usage: tri <const|interp> <out.raw> [W H f16]
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tri_vert.h"
#include "const_frag.h"
#include "interp_frag.h"
#include "coord_frag.h"
static int W = 64, H = 64;
static VkFormat FMT = VK_FORMAT_R8G8B8A8_UNORM;
static int BPP = 4;
#define CK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s = %d\n", #x, r_); exit(1); } } while (0)
static PFN_vkGetInstanceProcAddr gipa;
#define F(n) static PFN_##n n
F(vkCreateInstance); F(vkEnumeratePhysicalDevices); F(vkGetPhysicalDeviceProperties); F(vkCreateDevice);
F(vkGetDeviceQueue); F(vkCreateImage); F(vkGetImageMemoryRequirements); F(vkAllocateMemory); F(vkBindImageMemory);
F(vkGetPhysicalDeviceMemoryProperties); F(vkCreateImageView); F(vkCreateShaderModule); F(vkCreatePipelineLayout);
F(vkCreateGraphicsPipelines); F(vkCreateCommandPool); F(vkAllocateCommandBuffers); F(vkBeginCommandBuffer);
F(vkCmdPipelineBarrier); F(vkCmdBeginRendering); F(vkCmdBindPipeline); F(vkCmdDraw); F(vkCmdEndRendering);
F(vkEndCommandBuffer); F(vkQueueSubmit); F(vkQueueWaitIdle); F(vkMapMemory); F(vkGetImageSubresourceLayout);
F(vkCmdSetViewport); F(vkCmdSetScissor);
#define LI(n) n = (PFN_##n)gipa(inst, #n)
int main(int argc, char **argv) {
  if (argc < 3) return 2;
  int interp = !strcmp(argv[1], "interp");
  // coord: RG32_UINT OPTIMAL image, PS writes (x, y); the raw allocation is dumped (tiling probe).
  int coord = !strcmp(argv[1], "coord");
  if (coord) { FMT = VK_FORMAT_R32G32_UINT; BPP = 8; }
  if (argc >= 5) { W = atoi(argv[3]); H = atoi(argv[4]); }
  if (argc >= 6 && !strcmp(argv[5], "f16")) { FMT = VK_FORMAT_R16G16B16A16_SFLOAT; BPP = 8; }
  void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
  gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  VkInstance inst = 0;
  LI(vkCreateInstance);
  VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
  CK(vkCreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai}, 0, &inst));
  LI(vkEnumeratePhysicalDevices); LI(vkGetPhysicalDeviceProperties); LI(vkCreateDevice); LI(vkGetDeviceQueue);
  LI(vkCreateImage); LI(vkGetImageMemoryRequirements); LI(vkAllocateMemory); LI(vkBindImageMemory);
  LI(vkGetPhysicalDeviceMemoryProperties); LI(vkCreateImageView); LI(vkCreateShaderModule); LI(vkCreatePipelineLayout);
  LI(vkCreateGraphicsPipelines); LI(vkCreateCommandPool); LI(vkAllocateCommandBuffers); LI(vkBeginCommandBuffer);
  LI(vkCmdPipelineBarrier); LI(vkCmdBeginRendering); LI(vkCmdBindPipeline); LI(vkCmdDraw); LI(vkCmdEndRendering);
  LI(vkEndCommandBuffer); LI(vkQueueSubmit); LI(vkQueueWaitIdle); LI(vkMapMemory); LI(vkGetImageSubresourceLayout);
  LI(vkCmdSetViewport); LI(vkCmdSetScissor);
  uint32_t n = 8; VkPhysicalDevice pds[8]; CK(vkEnumeratePhysicalDevices(inst, &n, pds));
  VkPhysicalDevice pd = 0;
  for (uint32_t i = 0; i < n; i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
    if (p.vendorID == 0x1002) { pd = pds[i]; break; } }
  if (!pd) { fprintf(stderr, "no AMD device\n"); return 1; }
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .dynamicRendering = 1};
  float prio = 1;
  VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio};
  VkDevice dev;
  CK(vkCreateDevice(pd, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f13, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi}, 0, &dev));
  VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);
  VkImage img;
  CK(vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
    .format = FMT, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1,
    .tiling = coord ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED}, 0, &img));
  VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, img, &mr);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  uint32_t mt = 0;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((mr.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & 6) == 6) { mt = i; break; }
  VkDeviceMemory mem;
  CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt}, 0, &mem));
  CK(vkBindImageMemory(dev, img, mem, 0));
  VkImageView view;
  CK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = FMT, .subresourceRange = {1, 0, 1, 0, 1}}, 0, &view));
  VkShaderModule vs, fs;
  CK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof(tri_vert), .pCode = tri_vert}, 0, &vs));
  CK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    .codeSize = coord ? sizeof(coord_frag) : interp ? sizeof(interp_frag) : sizeof(const_frag),
    .pCode = coord ? coord_frag : interp ? interp_frag : const_frag}, 0, &fs));
  VkPipelineLayout pl;
  CK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}, 0, &pl));
  VkPipelineShaderStageCreateInfo st[2] = {
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"}};
  VkFormat cf = FMT;
  VkPipelineRenderingCreateInfo pri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &cf};
  VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
  VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipeline pipe;
  CK(vkCreateGraphicsPipelines(dev, 0, 1, &(VkGraphicsPipelineCreateInfo){VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &pri,
    .stageCount = 2, .pStages = st,
    .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
    .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
    .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1},
    .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
    .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1},
    .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba},
    .pDynamicState = &(VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn},
    .layout = pl}, 0, &pipe));
  VkCommandPool pool; CK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, 0, &pool));
  VkCommandBuffer cb;
  CK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1}, &cb));
  CK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
  VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .image = img, .subresourceRange = {1, 0, 1, 0, 1}};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, 0, 0, 0, 1, &b);
  VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
  vkCmdBeginRendering(cb, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &ca});
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
  vkCmdSetViewport(cb, 0, 1, &(VkViewport){0, 0, W, H, 0, 1});
  vkCmdSetScissor(cb, 0, 1, &(VkRect2D){{0, 0}, {W, H}});
  vkCmdDraw(cb, 3, 1, 0, 0);
  vkCmdEndRendering(cb);
  b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, 0, 0, 0, 1, &b);
  CK(vkEndCommandBuffer(cb));
  CK(vkQueueSubmit(q, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, 0));
  CK(vkQueueWaitIdle(q));
  VkSubresourceLayout sl; vkGetImageSubresourceLayout(dev, img, &(VkImageSubresource){1, 0, 0}, &sl);
  unsigned char *p; CK(vkMapMemory(dev, mem, 0, mr.size, 0, (void **)&p));
  FILE *o = fopen(argv[2], "wb");
  if (coord) { fwrite(p, 1, mr.size, o); fclose(o); fprintf(stderr, "tri coord: %dx%d, %llu bytes raw, alignment %llu\n", W, H, (unsigned long long)mr.size, (unsigned long long)mr.alignment); return 0; }
  for (int y = 0; y < H; y++) fwrite(p + sl.offset + y * sl.rowPitch, BPP, W, o);
  fclose(o);
  fprintf(stderr, "tri: %dx%d bpp %d rowPitch %llu, first pixel %02x%02x%02x%02x\n", W, H, BPP, (unsigned long long)sl.rowPitch, p[0], p[1], p[2], p[3]);
  return 0;
}
