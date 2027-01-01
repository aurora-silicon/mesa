/* SPDX-License-Identifier: MIT */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "vk_alloc.h"
#include "vk_buffer.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"

static unsigned name_allocs, name_frees;

static VKAPI_ATTR void *VKAPI_CALL
name_allocate(void *data, size_t size, size_t alignment,
              VkSystemAllocationScope scope)
{
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   void *ptr = alloc->pfnAllocation(alloc->pUserData, size, alignment, scope);
   if (ptr)
      name_allocs++;
   return ptr;
}

static VKAPI_ATTR void VKAPI_CALL
name_free(void *data, void *ptr)
{
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   if (ptr)
      name_frees++;
   alloc->pfnFree(alloc->pUserData, ptr);
}

static void
set_name(struct vk_device *device, struct vk_buffer *buffer, const char *name)
{
   const VkDebugUtilsObjectNameInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
      .objectType = VK_OBJECT_TYPE_BUFFER,
      .objectHandle = (uint64_t)(uintptr_t)vk_buffer_to_handle(buffer),
      .pObjectName = name,
   };
   assert(vk_common_SetDebugUtilsObjectNameEXT(vk_device_to_handle(device),
                                               &info) == VK_SUCCESS);
}

int
main(void)
{
   struct vk_device device = {0};
   device.alloc = *vk_default_allocator();
   device.alloc.pfnAllocation = name_allocate;
   device.alloc.pfnFree = name_free;
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);

   struct vk_buffer buffer = {0};
   vk_object_base_init(&device, &buffer.base, VK_OBJECT_TYPE_BUFFER);

   set_name(&device, &buffer, "");
   assert(buffer.base.object_name == NULL);
   assert(name_allocs == 0 && name_frees == 0);

   set_name(&device, &buffer, "alpha");
   assert(strcmp(buffer.base.object_name, "alpha") == 0);
   set_name(&device, &buffer, "beta");
   assert(strcmp(buffer.base.object_name, "beta") == 0);
   assert(name_allocs == 2 && name_frees == 1);

   set_name(&device, &buffer, "");
   assert(buffer.base.object_name == NULL);
   assert(name_allocs == 2 && name_frees == 2);
   set_name(&device, &buffer, "");
   set_name(&device, &buffer, NULL);
   assert(buffer.base.object_name == NULL);
   assert(name_allocs == 2 && name_frees == 2);

   set_name(&device, &buffer, "gamma");
   set_name(&device, &buffer, NULL);
   assert(buffer.base.object_name == NULL);
   assert(name_allocs == 3 && name_frees == 3);

   vk_object_base_finish(&buffer.base);
   vk_object_base_finish(&device.base);
   puts("debug object name removal: PASS");
   return 0;
}
