# Aurora descriptor heap push-dispatch test

This standalone test exercises `VK_EXT_descriptor_heap` pipeline mappings for
`PUSH_DATA` uniform data and `INDIRECT_ADDRESS` storage-buffer data. It submits
two compute dispatches and checks all 1024 bytes of the host-visible buffer.

Generate the SPIR-V header and build from the Mesa source tree:

```sh
glslc --target-env=vulkan1.3 \
  -o /tmp/aurora_descriptor_heap_push_dispatch.spv \
  src/aurora/vulkan/tests/aurora_descriptor_heap_push_dispatch.comp
xxd -i /tmp/aurora_descriptor_heap_push_dispatch.spv \
  | sed -e 's#unsigned char _tmp_aurora_descriptor_heap_push_dispatch_spv\[\]#_Alignas(4) static const uint8_t aurora_descriptor_heap_push_dispatch_spv[]#' \
        -e 's#unsigned int _tmp_aurora_descriptor_heap_push_dispatch_spv_len#static const unsigned int aurora_descriptor_heap_push_dispatch_spv_size#' \
  > src/aurora/vulkan/tests/aurora_descriptor_heap_push_dispatch_spv.h
gcc -std=c11 -Wall -Wextra -Iinclude \
  -o /tmp/aurora-descriptor-heap-push-dispatch \
  src/aurora/vulkan/tests/test-aurora-descriptor-heap-push-dispatch.c -lvulkan
/tmp/aurora-descriptor-heap-push-dispatch
```

Exit status 0 means the test passed. Exit status 77 means the selected device
does not expose the required descriptor heap or host memory feature.
