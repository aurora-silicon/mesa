/* SPDX-License-Identifier: MIT */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

#include "vk_alloc.h"
#include "vk_device.h"
#include "vk_pipeline_layout.h"

int
main(void)
{
   struct vk_device device = {0};
   device.alloc = *vk_default_allocator();
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);

   const VkShaderStageFlagBits stages[] = {
      VK_SHADER_STAGE_VERTEX_BIT,
      VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
      VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT,
      VK_SHADER_STAGE_COMPUTE_BIT,
      VK_SHADER_STAGE_RAYGEN_BIT_KHR,
      VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
      VK_SHADER_STAGE_MISS_BIT_KHR,
      VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
      VK_SHADER_STAGE_CALLABLE_BIT_KHR,
      VK_SHADER_STAGE_TASK_BIT_EXT,
      VK_SHADER_STAGE_MESH_BIT_EXT,
   };
   static_assert(ARRAY_SIZE(stages) == MESA_VK_MAX_PUSH_CONSTANT_RANGES,
                 "test must cover the implementation limit");
   VkPushConstantRange ranges[ARRAY_SIZE(stages)];
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      ranges[i] = (VkPushConstantRange) {
         .stageFlags = stages[i],
         .offset = i * 4,
         .size = 4,
      };
   }

   for (unsigned n = 0; n <= ARRAY_SIZE(stages); n++) {
      const VkPipelineLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = n,
         .pPushConstantRanges = ranges,
      };
      struct vk_pipeline_layout *layout =
         vk_pipeline_layout_zalloc(&device, sizeof(*layout), &info);
      assert(layout && layout->push_range_count == n);
      for (unsigned i = 0; i < n; i++) {
         assert(layout->push_ranges[i].stageFlags == ranges[i].stageFlags);
         assert(layout->push_ranges[i].offset == ranges[i].offset);
         assert(layout->push_ranges[i].size == ranges[i].size);
      }
      vk_pipeline_layout_unref(&device, layout);
   }

   vk_object_base_finish(&device.base);
   puts("pipeline layout range capacity: PASS");
   return 0;
}
