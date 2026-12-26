# Copyright 2026 Aurora Silicon contributors
# SPDX-License-Identifier: MIT

aurora_d3d12_winddk = get_option('aurora-d3d12-winddk-dir')
aurora_d3d12_dxil_inc = get_option('aurora-d3d12-dxil-spirv-inc')
aurora_d3d12_dxil_libdir = get_option('aurora-d3d12-dxil-spirv-libdir')

aurora_d3d12_c_args = [
  '-UWIN32_LEAN_AND_MEAN',
  '-DVK_USE_PLATFORM_WIN32_KHR',
  '-DAGX_WIN_D3DKMT=1',
  '-I' + aurora_d3d12_winddk,
  '-Wno-unknown-pragmas',
  '-Wno-missing-field-initializers',
  '-Wno-unused-parameter',
  '-Wno-unused-function',
  '-Wno-c2x-extensions',
]

aurora_d3d12_link_args = [
  '-Wl,--kill-at',
  '-Wl,--gc-sections',
  '-nostdlib++',
  '-static-libgcc',
  '-Wl,-Bstatic',
  '-lc++',
  '-lunwind',
  '-lwinpthread',
  '-Wl,-Bdynamic',
  '-ladvapi32',
  '-lgdi32',
  '-lkernel32',
  '-luser32',
]

if aurora_d3d12_dxil_inc == '' or aurora_d3d12_dxil_libdir == ''
  error('aurora-d3d12 requires -Daurora-d3d12-dxil-spirv-inc and -Daurora-d3d12-dxil-spirv-libdir')
endif
aurora_d3d12_c_args += [
  '-DAURORA_D3D12_HAVE_DXIL_SPIRV=1',
  '-I' + aurora_d3d12_dxil_inc,
]
aurora_d3d12_link_args += [
  aurora_d3d12_dxil_libdir / 'libdxil-spirv.a',
  aurora_d3d12_dxil_libdir / 'libdxbc_spv_module.a',
  aurora_d3d12_dxil_libdir / 'subprojects' / 'dxbc-spirv' / 'libdxbc_spv.a',
]

aurora_d3d12_files = files(
  'aurora_d3d12.h',
  'aurora_d3d12_ww_track.h',
  'aurora_d3d12_adapter.c',
  'aurora_d3d12_format.c',
  'aurora_d3d12_memory.c',
  'aurora_d3d12_descriptors.c',
  'aurora_d3d12_shader.c',
  'aurora_d3d12_cmdlist.c',
  'aurora_d3d12_queue.c',
  'aurora_d3d12_video.c',
  'aurora_d3d12_rt.c',
  'aurora_d3d12_rt_pipeline.c',
)

aurora_d3d12_inc = [
  inc_gallium,
  inc_gallium_aux,
  inc_include,
  inc_src,
  inc_asahi,
  libasahi_lib_inc_win,
  include_directories('../vulkan'),
  include_directories('../libagx'),
  include_directories('../../vulkan/wsi'),
]

aurora_d3d12_deps = [
  idep_mesautil,
  idep_nir_headers,
  idep_agx_pack,
  idep_vulkan_runtime_headers,
  idep_vulkan_util_headers,
]

libaurora_d3d12 = static_library(
  'aurora_d3d12',
  [aurora_d3d12_files, hk_entrypoints[0], libagx_shaders[0]],
  include_directories : aurora_d3d12_inc,
  dependencies : aurora_d3d12_deps,
  c_args : aurora_d3d12_c_args,
  gnu_symbol_visibility : 'hidden',
)

libaurora_d3d12_dll = shared_library(
  'AuroraD3D12',
  [],
  vs_module_defs : 'AuroraD3D12.def',
  link_whole : [libaurora_d3d12, libhk],
  link_with : [libvulkan_runtime, libvulkan_lite_runtime, libvulkan_instance, libvulkan_wsi],
  link_args : aurora_d3d12_link_args,
  link_language : 'cpp',
  gnu_symbol_visibility : 'hidden',
  name_prefix : '',
  install : true,
)

if with_tests
  # The real Map, Unmap and command recording code against a fake GPU.
  test('aurora-d3d12-map-coherency',
    executable('aurora-d3d12-map-coherency',
      ['tests/map_coherency_test.c', hk_entrypoints[0], libagx_shaders[0]],
      objects : libaurora_d3d12.extract_objects(
        'aurora_d3d12_cmdlist.c',
        'aurora_d3d12_descriptors.c',
        'aurora_d3d12_format.c',
        'aurora_d3d12_memory.c',
        'aurora_d3d12_rt.c',
      ),
      include_directories : aurora_d3d12_inc,
      dependencies : aurora_d3d12_deps,
      c_args : aurora_d3d12_c_args,
      # d3d10umddi.h defines its constants in every C file that includes it.
      link_args : ['-Wl,--allow-multiple-definition'],
    ),
    suite : ['asahi'],
  )
endif
