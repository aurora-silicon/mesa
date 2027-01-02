/* Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise VK_EXT_descriptor_heap mapping sources used by compute dispatch.
 * The test is intentionally standalone so it can run against a development
 * Vulkan driver without installing the rest of Mesa.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "aurora_descriptor_heap_push_dispatch_spv.h"

#define CHECK(call) do { \
   VkResult result_ = (call); \
   if (result_ != VK_SUCCESS) { \
      fprintf(stderr, "FAIL: %s returned %d\n", #call, result_); \
      return 1; \
   } \
} while (0)

#define SKIP(message) do { puts("SKIP: " message); return 77; } while (0)

int main(void)
{
   VkInstance instance;
   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_4 };
   VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));

   uint32_t device_count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &device_count, NULL));
   if (device_count == 0)
      SKIP("no Vulkan device");
   VkPhysicalDevice devices[device_count];
   CHECK(vkEnumeratePhysicalDevices(instance, &device_count, devices));
   VkPhysicalDevice physical = devices[0];

   VkPhysicalDeviceProperties properties;
   vkGetPhysicalDeviceProperties(physical, &properties);
   printf("device: %s\n", properties.deviceName);

   uint32_t extension_count = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(physical, NULL, &extension_count, NULL));
   VkExtensionProperties extensions[extension_count ? extension_count : 1];
   CHECK(vkEnumerateDeviceExtensionProperties(physical, NULL, &extension_count, extensions));
   bool has_heap_extension = false;
   for (uint32_t i = 0; i < extension_count; i++)
      has_heap_extension |= strcmp(extensions[i].extensionName,
                                   VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) == 0;
   if (!has_heap_extension)
      SKIP("VK_EXT_descriptor_heap is unavailable");

   VkPhysicalDeviceDescriptorHeapFeaturesEXT heap = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &heap };
   vkGetPhysicalDeviceFeatures2(physical, &features);
   if (!heap.descriptorHeap)
      SKIP("descriptorHeap feature is unavailable");

   uint32_t queue_count = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(physical, &queue_count, NULL);
   VkQueueFamilyProperties queues[queue_count ? queue_count : 1];
   vkGetPhysicalDeviceQueueFamilyProperties(physical, &queue_count, queues);
   uint32_t queue_family = queue_count;
   for (uint32_t i = 0; i < queue_count; i++) {
      if (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queue_family = i; break; }
   }
   if (queue_family == queue_count)
      SKIP("no compute queue");

   float priority = 1.0f;
   VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = queue_family, .queueCount = 1,
      .pQueuePriorities = &priority };
   VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
      .bufferDeviceAddress = VK_TRUE, .pNext = &heap };
   const char *device_extensions[] = { VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME };
   VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &bda,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = 1, .ppEnabledExtensionNames = device_extensions };
   VkDevice device;
   CHECK(vkCreateDevice(physical, &device_info, NULL, &device));

   VkShaderModuleCreateInfo shader_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(aurora_descriptor_heap_push_dispatch_spv),
      .pCode = (const uint32_t *)aurora_descriptor_heap_push_dispatch_spv };
   VkShaderModule shader;
   CHECK(vkCreateShaderModule(device, &shader_info, NULL, &shader));
   VkDescriptorSetAndBindingMappingEXT mappings[] = {
      { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
        .bindingCount = 1, .resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT,
        .source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT,
        .sourceData.pushDataOffset = 0 },
      { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
        .firstBinding = 1, .bindingCount = 1,
        .resourceMask = VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT,
        .source = VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT,
        .sourceData.indirectAddress = { .pushOffset = 16, .addressOffset = 8 } },
   };
   VkShaderDescriptorSetAndBindingMappingInfoEXT mapping = {
      .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
      .mappingCount = 2, .pMappings = mappings };
   VkPipelineCreateFlags2CreateInfo flags = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT };
   VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext = &flags,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &mapping, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = shader, .pName = "main" } };
   VkPipeline pipeline;
   puts("creating compute pipeline (PUSH_DATA + INDIRECT_ADDRESS)");
   CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, NULL, &pipeline));

   PFN_vkCmdPushDataEXT push_data = (PFN_vkCmdPushDataEXT)
      vkGetDeviceProcAddr(device, "vkCmdPushDataEXT");
   if (!push_data) { fprintf(stderr, "FAIL: vkCmdPushDataEXT is unavailable\n"); return 1; }
   VkBufferCreateInfo buffer_info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 1024, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(device, &buffer_info, NULL, &buffer));
   VkMemoryRequirements requirements;
   vkGetBufferMemoryRequirements(device, buffer, &requirements);
   VkPhysicalDeviceMemoryProperties memory_properties;
   vkGetPhysicalDeviceMemoryProperties(physical, &memory_properties);
   uint32_t memory_type = memory_properties.memoryTypeCount;
   for (uint32_t i = 0; i < memory_properties.memoryTypeCount; i++) {
      VkMemoryPropertyFlags flags_ = memory_properties.memoryTypes[i].propertyFlags;
      if ((requirements.memoryTypeBits & (1u << i)) &&
          (flags_ & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
          (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
         memory_type = i; break;
      }
   }
   if (memory_type == memory_properties.memoryTypeCount)
      SKIP("no coherent host-visible memory");
   VkMemoryAllocateFlagsInfo allocate_flags = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
   VkMemoryAllocateInfo allocate_info = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &allocate_flags, .allocationSize = requirements.size,
      .memoryTypeIndex = memory_type };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(device, &allocate_info, NULL, &memory));
   CHECK(vkBindBufferMemory(device, buffer, memory, 0));
   uint32_t *mapped;
   CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, (void **)&mapped));
   VkBufferDeviceAddressInfo address_info = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer };
   VkDeviceAddress base = vkGetBufferDeviceAddress(device, &address_info);
   if (!base) { fprintf(stderr, "FAIL: buffer has no device address\n"); return 1; }
   uint32_t expected[256];
   memset(expected, 0xcd, sizeof(expected));
   for (unsigned k = 0; k < 2; k++) {
      VkDeviceAddress target = base + 512 + 256 * k;
      memcpy(&expected[64 * k + 2], &target, sizeof(target));
   }
   memcpy(mapped, expected, sizeof(expected));

   VkQueue queue;
   vkGetDeviceQueue(device, queue_family, 0, &queue);
   VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = queue_family };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(device, &pool_info, NULL, &pool));
   VkCommandBufferAllocateInfo command_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
   VkCommandBuffer command;
   CHECK(vkAllocateCommandBuffers(device, &command_info, &command));
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   CHECK(vkBeginCommandBuffer(command, &begin));
   vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   const uint32_t values[] = { 0x1234abcd, 0xfedc9876 };
   for (unsigned k = 0; k < 2; k++) {
      uint32_t data[6] = { values[k] };
      VkDeviceAddress table = base + 256 * k;
      memcpy(&data[4], &table, sizeof(table));
      VkPushDataInfoEXT push = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
         .data = { .address = data, .size = sizeof(data) } };
      push_data(command, &push);
      vkCmdDispatch(command, 1, 1, 1);
      expected[128 + 64 * k] = values[k];
   }
   VkMemoryBarrier barrier = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
   vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
   CHECK(vkEndCommandBuffer(command));
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &command };
   CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   printf("out[512]=%08x out[768]=%08x\n", mapped[128], mapped[192]);
   for (unsigned i = 0; i < 256; i++) {
      if (mapped[i] != expected[i]) {
         fprintf(stderr, "FAIL: word %u expected %08x got %08x\n", i, expected[i], mapped[i]);
         return 1;
      }
   }
   puts("PASS (2 dispatches, 1024 bytes verified)");
   return 0;
}
