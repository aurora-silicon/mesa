/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Private native compute import, included after the shader lifecycle helpers.
 * The accepted .text is the complete Apple-compiled SiriBlur shader. Both its
 * constant program and main are authenticated before executable allocation.
 */
PUBLIC VkResult
isim_create_siri_blur(VkDevice device, const void *text, size_t size,
                      const uint32_t local[3], VkPipeline *out);

PUBLIC VkResult
isim_create_siri_blur(VkDevice device, const void *text, size_t size,
                      const uint32_t local[3], VkPipeline *out)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const enum agx_chip chip = dev->dev.chip;
   const bool m5 = chip == AGX_CHIP_G17S;
   const char *expected = m5
      ? "c307da208ec1335de33a82f2976afa577db2e329f380b361abc494f524134360"
      : "84eccd41b1d66e5e238d20765c5e40bf00cda5a6503af27700b294f42a7df39e";
   if (dev->vk.shader_ops != &hk_device_shader_ops || !text || !local ||
       !out || size != (m5 ? 888 : 848) ||
       (!m5 && chip != AGX_CHIP_G15S && chip != AGX_CHIP_G16G &&
        chip != AGX_CHIP_G17P))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   const struct vk_properties *limits = &dev->vk.physical->properties;
   uint64_t threads = 1;
   for (unsigned i = 0; i < 3; ++i) {
      if (!local[i] || local[i] > limits->maxComputeWorkGroupSize[i])
         return VK_ERROR_FEATURE_NOT_PRESENT;
      threads *= local[i];
   }
   if (threads > limits->maxComputeWorkGroupInvocations)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   uint8_t owned[888];
   memcpy(owned, text, size);
   blake3_hash digest;
   char hex[BLAKE3_HEX_LEN];
   _mesa_blake3_compute(owned, size, digest);
   _mesa_blake3_format(hex, digest);
   if (strcmp(hex, expected))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   const mesa_shader_stage stage = MESA_SHADER_COMPUTE;
   struct hk_api_shader *obj = vk_shader_zalloc(
      &dev->vk, &hk_shader_ops, stage, NULL, hk_api_shader_size(stage, 0));
   if (!obj)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   struct hk_shader *s = &obj->variants[0];
   s->info = (struct hk_shader_info){
      .stage = stage, .set_count = 2, .isim_siri_blur = true,
      .reads_external_memory = true, .writes_external_memory = true,
      .reads_images = true, .reads_storage_images = true, .writes_images = true,
      .agx3_root_reads = HK_ROOT_READS_PUSH, .agx3_push_read_dwords = 0xfff,
   };
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->b.info = (struct agx_shader_info){
      .stage = stage, .workgroup_size = {local[0], local[1], local[2]},
      .binary_size = size, .main_offset = 448, .main_size = size - 448,
      .nr_gprs = 24, .agx3_staging_known = true, .agx3_staging_halfs = 40,
      .push_count = 48,
      .has_preamble = true, .preamble_size = m5 ? 432 : 430,
      .nr_preamble_gprs = m5 ? 18 : 16, .agx3_preamble_staging_known = true,
      .agx3_preamble_staging_halfs = 0,
      .agx3_preamble_uniform_inputs = true, .agx3_preamble_tps_inputs = true,
   };

   /* GPU_METADATA live-in halves u0..3 and u12..19. The loader copies
    * these into consecutive TPS slots, starting at half 8. */
   const uint64_t live[AGX3_CPROG_INPUT_WORDS] = {UINT64_C(0xff00f)};
   VkResult result = hk_init_link_ht(s, stage);
   if (result != VK_SUCCESS)
      goto fail;
   if (!agx3_cprog_inputs_init(live, &s->b.info.agx3_preamble_inputs)) {
      result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      goto fail;
   }
   s->b.info.preamble_scratch_size = s->b.info.agx3_preamble_inputs.storage_bytes;
   if (!hk_agx3_compute_cprog_supported(chip, agx_dev_native_compute_preamble(&dev->dev),
                                        stage, &s->info, &s->b.info, 1u << 16)) {
      result = VK_ERROR_FEATURE_NOT_PRESENT;
      goto fail;
   }
   s->b.binary = malloc(size);
   if (!s->b.binary) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }
   memcpy(s->b.binary, owned, size);
   s->code_ptr = s->b.binary;
   s->code_size = size;
   result = hk_upload_shader(dev, s);
   if (result != VK_SUCCESS)
      goto fail;
   s->compiled = true;
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, digest, sizeof(digest));
   result = vk_create_imported_compute_pipeline(&dev->vk, &obj->vk, out);
   vk_shader_unref(&dev->vk, &obj->vk);
   return result;

fail:
   hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
   return result;
}
