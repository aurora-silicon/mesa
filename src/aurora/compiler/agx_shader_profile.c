/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_shader_profile.h"
#include "agx_nir.h"
#include "nir_builder.h"
#include "nir_control_flow.h"

/* Sorted by the full SPIR-V digest already computed by the frontend.
 * Different translation options, including a different module with the
 * same debug name, must go through the default policy. The profile only
 * enables the corresponding passes. Each still checks its input IR.
 */
static const struct {
   uint8_t digest[32];
   mesa_shader_stage stage;
   struct agx_shader_profile policy;
} profiles[] = {
   {"\x05\xc8\x25\x7b\x68\xb2\x29\xb8\xea\xe0\x5d\x87\x7e\x05\xe2\x86\xc6\x6a\x57\x7c\xb2\x1d\xf5\xea\x48\xea\x4e\xd8\x7a\x49\x8e\xab",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x06\x0e\x71\x05\x3f\x33\xf6\xaf\xc4\x61\x18\xb8\x43\x45\xe7\xc1\x9f\xaf\xf1\xf3\xea\x6b\x39\xaf\xad\xf6\x3e\xb7\xd6\xf3\x6e\x21",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x07\x71\x92\x06\x82\x04\xe1\xf3\x01\x6a\xc1\xc9\x60\xf5\xac\xb5\xfa\x66\x9f\xa3\xe6\x19\xbe\x3a\x8a\x51\x8c\xf3\x28\xf2\xd3\x49",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x0b\xa5\xc0\x44\xd6\xc8\x77\xf0\xdf\xc2\x5c\x4c\x32\x8c\x80\xc6\x35\x93\xb2\x85\xc7\xdc\x80\x61\x88\x30\xed\x97\xf8\xde\xa8\x8a",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0xff}},
   {"\x0b\xe5\xc0\x22\xd3\x4e\xc2\x21\xc8\xf0\xd9\x83\xb3\xbf\x19\xb9\x0e\x50\x94\x18\xab\xaf\x8b\x78\x93\x16\x61\xd9\x11\xa0\x20\x92",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 6, .sectors = 0xff}},
   {"\x0c\xc0\x91\x1a\xb3\xfd\x37\x1d\xf1\x3d\x50\x29\x4f\x7e\x7a\xc5\x62\x6a\xe4\x58\x2b\x37\xd3\x58\xe2\x9f\x60\x0f\xa4\x0c\x7d\x9c",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_FACES}},
   {"\x0d\x18\xa1\x8b\xf2\xc0\xe9\x21\x79\x29\x3b\x93\xec\xe5\x9b\xcd\x3c\x55\x0d\x5f\x17\x7f\x62\xa7\x96\x98\x65\x88\x63\x66\x98\xaf",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x0d\x85\x46\x76\x73\xc2\x99\xdd\x72\xd6\xa5\x27\x5f\xcc\x4d\x8b\x5e\x6e\x47\xd9\x9a\xfa\x6b\xe8\xe3\xfa\x9c\xf2\xe7\xfa\xe6\xf3",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0xff}},
   {"\x0d\xd5\x6d\x76\xc6\x25\x5b\xd7\xe5\xd2\x36\x55\x7e\xc6\x90\x66\x9e\xb9\xf9\x07\xc7\x99\x69\x56\x6d\x8c\xd5\xcb\x63\x30\xd0\x78",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x0e\x18\x26\x9d\xb1\xda\x75\x6a\xdf\x64\x99\xe2\x21\xa8\x15\x4c\x91\xc3\x0b\x2c\x1f\x3c\x6b\x75\x03\x8d\x9f\x7e\x35\x45\x31\x23",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x0e\xfb\xa4\x73\x6c\x05\x34\x31\xd7\xea\x28\x22\x0e\xdd\x34\x7a\x56\x4a\x6d\x7d\x85\x15\x4c\x28\xb6\xc3\xa4\xc4\x12\x0d\xee\x54",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x10\x43\xca\x0d\x84\x2c\x5b\x85\x74\xb8\x35\xdf\xe0\x19\x2d\x56\x3d\xce\x07\x02\xb6\x76\x2d\x22\x06\xca\xe1\x87\x98\x27\xa8\x93",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x12\x98\x4b\xea\x66\x89\x48\x54\x0f\xcf\x1d\x43\x5d\x4f\x84\xac\x1b\x89\xa0\xb0\xd9\x4c\x6f\x70\xf1\x5e\x6d\x67\x65\x38\x16\x79",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x13\x29\x52\x58\x8f\x1c\x57\x8c\x91\x8a\x55\xe6\x0e\xa6\xb1\x88\x8f\x84\xdc\xc5\x67\xb5\x5d\x7e\x73\x49\xd7\x14\xeb\xd7\x2e\x55",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_RAY4,
     .remat = AGX_REMAT_RAY4,
     .special = 10,
     .simple = 2,
     .priority = 1}},
   {"\x14\x8a\x94\xca\x43\xbe\xe1\x2a\x36\xd0\xd1\x83\x54\xc0\x4d\x36\xce\xfb\x0d\xbe\xcc\x15\x54\xf9\x36\x07\xd8\x85\xa0\x27\xde\x7b",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x15\x7c\x40\x9b\xf4\x47\x9a\xba\xef\x3b\xbf\xdd\xa7\x1b\xd6\x48\x92\x20\x41\x7d\x7f\xb3\x2a\xe4\xfb\x12\x1b\x63\xf5\xbc\x31\x65",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x18\x61\x62\xb5\x3c\x92\xa3\xbe\xdb\xe5\x45\xb4\xe6\x6c\x31\x9a\xd6\xba\xe9\x0b\x99\xf5\xb1\x54\x42\x1f\xba\x2e\xf7\xf7\x43\xd6",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0x16}},
   {"\x18\x89\xc3\x56\x2d\x09\xbb\xc6\xa3\x9c\x0c\x5d\xec\x79\xed\x87\x67\xb5\xdc\xa4\x73\x5a\xdd\xa9\xe9\x98\x2c\x38\x95\xfd\xcf\xa8",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x18\xd3\xa1\xf5\xfa\xae\xba\x22\x4a\x49\xd0\xdf\x09\xa5\x76\xd6\x8a\x7d\xbd\x8b\xe6\x9d\x96\x67\x91\x0d\xd8\xe6\xb3\x3f\x14\x63",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x18\xf6\x9a\x3a\x88\x5a\x2f\xc9\x6b\x00\xbc\xf5\x64\xa4\x79\x0a\x53\x76\xfc\xa3\xcd\xb5\xd5\x36\xb5\xe7\xe8\x97\xc7\xda\xb1\xb1",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x1d\x57\x8e\x5c\x2e\xaa\x07\xb4\x14\x22\x6a\xb5\xf6\x54\x78\x00\xfa\x02\xe1\x86\xb0\xec\x13\x62\x24\xc7\x10\x13\x08\x38\x7f\xec",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x22\xa0\x04\xb9\xc2\x5e\x51\x0a\x86\x2f\x5b\xc3\x76\xaa\x55\xaf\xbb\xa0\x88\x82\x9c\x59\x61\x0f\x23\x71\x59\x70\x18\x96\x11\x41",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x23\xbe\xde\x43\x11\x73\x64\x54\xb6\xfa\x84\xca\xaa\xcd\x3a\xa5\x06\x34\xf9\x3e\x7f\x60\x80\x9f\x02\xca\x08\x87\xca\xb5\x53\x1a",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x2d\xe8\xcc\x2e\x43\x12\x8b\xdb\xcd\x69\xe2\x0e\x37\x0c\xb5\xf3\x9d\xc6\xb8\x59\x70\x32\xa9\xf5\xbb\x38\xf5\x60\xf3\x87\x3c\x1b",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x2e\x6b\x10\x35\x37\xa9\xbe\x77\x32\x9f\x3b\x1c\x23\x6b\xb4\x50\x36\x2e\xe9\xf1\xfa\xfd\x2b\x4d\xaa\xb6\xe9\x22\xa2\x1a\x24\x37",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .special = 10, .simple = 2, .priority = 1}},
   {"\x33\x70\x17\xe8\x8f\xed\x0f\x67\xbe\x9f\x21\xf5\x90\x39\x4f\xc1\x1a\xc5\x07\x74\x0b\x27\x8c\x81\x22\x69\xea\xe3\xdb\x7c\x73\xd9",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x39\x45\xb9\x52\x99\x31\x67\xad\x6a\x0b\xa8\x44\x89\xd2\xe4\x04\xd8\xfc\x3d\xe3\xcd\x73\x7e\x96\xe9\xa4\x84\x65\x5c\xac\xbd\x49",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 7, .sectors = 0xff}},
   {"\x3a\x9d\x07\xd6\xeb\x6b\x45\x46\x7d\xa5\x06\x23\xef\x52\x31\x5e\x3f\x2a\xf4\xb5\xde\xc5\x7d\x48\x94\x62\x7c\xdf\x62\xce\x90\x0f",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0x16}},
   {"\x3d\x54\x73\x43\x12\x74\x42\xf8\x49\x5b\x67\xbd\x92\xd4\x68\x3e\xea\xfd\xb3\x46\xb4\x0f\x2b\x23\xd5\x58\xe9\x92\x43\xf0\x53\x73",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x40\xe7\x66\x0f\xe2\xd5\xda\x1e\x62\x90\xa1\x97\x8c\x79\x22\x23\x75\xa4\x5c\x84\xe4\x94\xea\x78\x82\x9a\x6d\x7a\x3a\xa4\x52\x2f",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 7, .sectors = 0x07}},
   {"\x49\x12\x42\xde\x76\x01\xd4\xb2\x3a\xab\xec\x0e\xd0\xb4\xb1\x4a\x79\x9d\xc4\xd6\xf7\x7c\xf9\x14\x20\xe3\x63\xa5\xc2\x81\x66\x18",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_FRAGMENT, .remat = AGX_REMAT_OPAQUE}},
   {"\x4c\x19\xb4\xf1\x4c\x04\xdf\x35\xf0\x99\x3a\x3d\xbe\x2a\x73\xf7\xc8\x9d\x03\x82\xb5\x96\xd5\x43\x6e\x87\xa0\xd0\x9e\x1f\xea\xad",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x4f\x9f\x2a\x2c\x8d\x2b\xbd\x86\xea\x14\x49\xb4\xd9\xb6\x0d\x34\xed\xf8\x9d\x3a\x46\x62\x4b\x10\xaf\x83\xd0\x0c\x8d\x6a\x57\x88",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x53\x2b\xdf\x1b\xde\xfa\x53\x5b\x71\x27\x26\x29\xa1\x80\x01\x8a\x23\xca\x0f\xd3\xfc\x2d\x24\x19\x2d\x98\xcb\x86\x28\x07\x64\x28",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x53\xe9\xc9\x1a\xbb\xbb\xf2\xf8\x1a\x19\xb1\x5e\x77\x52\xff\xff\xa0\x18\x0e\x60\x28\xb2\x79\xd6\xb4\xef\xb0\xa8\x8e\x84\x43\xfc",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0x16}},
   {"\x56\x98\x30\xe2\xb5\x0e\x80\xee\x31\xaa\x9a\x1c\xd2\xb6\xfa\x53\x34\x64\x37\xeb\x01\x11\xe1\xc5\xed\x79\xa2\xe3\x82\x4e\x89\xcc",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 6, .sectors = 0xff}},
   {"\x5a\xc6\xc8\xf0\xb5\x4c\x1c\xc4\x90\x91\xe6\xcc\xd7\x98\x1f\x16\x10\x5c\xc7\x06\xdd\xd8\xc7\xc8\x94\x40\x43\x36\x9b\x22\x77\x95",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x5b\x9e\x8a\x9a\x04\xd9\x7a\x9e\x2d\xb0\x52\x75\xf5\x55\xd1\xb1\x1b\x19\x1e\x52\xc6\x5e\x94\x12\x0a\x5d\x6a\x6a\xa4\x7a\x45\x67",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x5d\x37\x46\x4b\x6f\xed\x58\x9d\x50\x06\x97\xa4\xca\xae\x81\xe4\x0f\xac\xbe\x49\x1e\xe6\x14\x4b\xc2\xce\x84\x19\x1e\x36\x07\xc7",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_FRAGMENT, .remat = AGX_REMAT_COMPOSITE}},
   {"\x67\x4f\x1e\xbd\xbc\xa7\xad\x1c\x79\x52\x93\x01\x3b\x6f\x79\x0a\x21\x71\x94\x39\x0c\x8e\xe8\x9c\x71\x96\x03\x8e\x89\xad\xba\x02",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x6c\xd3\xa6\xe2\xde\x4c\x90\x95\x02\xc8\x12\xda\x8d\x13\x4f\x44\x46\x4b\x66\x3c\x4d\x44\x34\xa6\x39\x06\x4c\x7a\x8d\x95\xad\x05",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x6d\x6a\x6b\x35\x98\x59\xb4\xf6\x9b\x02\xe1\x91\x10\xf8\x24\xba\x62\x86\x7b\x0a\xeb\x04\x14\xe2\xa7\x75\x40\x91\xb0\x0d\x4f\xb5",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_FRAGMENT, .remat = AGX_REMAT_OPAQUE}},
   {"\x6e\x88\x36\xc0\x98\x3e\x60\xab\x60\x10\x49\xee\x68\xde\x86\x09\x9c\x0c\x4e\xb5\x18\xd2\xb9\x1b\x5d\xfe\x82\x54\xa5\x61\xeb\xda",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x70\xd0\xfc\xd9\xb4\x64\x0a\x07\xdb\x5e\x24\xad\x3e\xfe\x75\x30\x92\x5e\x2d\xbf\x33\x96\x35\xc3\xfc\xb9\x39\x34\x46\x42\xcf\x0f",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x73\xae\x03\xa7\xa2\x0c\x96\x68\xc4\x1d\xcf\x60\x38\x6b\x90\xc3\x7c\x43\x32\x64\x19\xd6\xc5\x39\xdd\x1c\x13\x82\x4c\xa9\xb1\xb0",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x79\xd4\x50\xf6\x20\x4c\x63\xe7\x56\x8a\xfd\x4c\x27\x42\xf4\x4a\xfd\xe4\x67\xe2\xca\xe5\x8b\x11\xda\x92\x5a\x8c\x10\x11\x0e\x62",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x7c\x7c\x17\x3c\x4c\xe5\x88\x31\x84\xaf\xc0\x3c\xfd\x4c\xef\x38\x78\x46\x88\xf3\xd5\x49\xcd\x95\x8f\xb0\x06\x0d\xa7\x90\xea\x16",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x7c\xf8\xc6\xf1\x31\x05\xf1\xe3\xa1\x2a\xcb\x41\xc9\x0e\xf5\xeb\x20\x21\x0e\x3d\x45\x16\xff\xc4\xb2\xfd\x9f\x3c\xaa\x8f\x12\xad",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x80\x6c\x39\x9c\xe0\xab\x25\x71\xaf\x8f\xb5\x8c\x5a\x6e\xfc\xd9\xf2\xf8\x17\x5b\xec\x64\x41\xda\x6e\xd4\x59\xae\x46\xaf\x9e\x26",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_TRANSPARENT}},
   {"\x85\x2b\x11\x78\xd7\x19\xdc\x1a\x70\x51\x35\xa3\x63\xf2\x0c\x00\x80\xeb\xf7\xb7\x07\xa3\x3b\xad\x1c\xd0\x7d\x71\x5e\xa8\x6c\xaa",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x8b\xf2\x08\x85\x16\x6d\x49\x85\x3f\x83\x0f\x31\x9f\x6c\xec\xc6\xae\xff\x8b\x10\xb6\xa1\x5a\xe2\x10\xf8\x33\x2a\xec\xd2\xec\x7f",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x95\x16\xb2\xa4\x9f\xee\x17\xef\x6f\x36\x42\x53\x62\x89\x6a\x07\x6d\x9d\x06\xcf\x4c\xb1\xed\xc8\xa4\x25\x16\x52\x85\xba\x31\xd4",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x96\x57\x59\x31\xea\x90\x83\x2e\xa0\x98\xc6\x22\x52\xae\x90\x02\x24\x88\xbb\xf9\x22\xda\xe7\x3a\x91\xe0\xd6\x39\x3c\x1c\x86\xad",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\x96\xf0\x20\xbc\xa0\xbe\x5c\xef\x13\xf2\x81\xfc\x40\xac\xb6\xa6\x49\x94\x51\xb8\xaf\x99\x81\x2f\xd9\xad\x43\x98\xab\xba\xca\xfe",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .remat = AGX_REMAT_LIGHTS_A}},
   {"\x97\x0f\xe1\x72\x66\x4c\x33\x26\xa0\x09\xf3\x02\xc9\x93\x29\x7e\x8f\x71\xc2\xe8\xea\x7f\x1f\x80\xba\xdf\x0f\x6c\x7e\x5d\xde\xa9",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0x16}},
   {"\xa3\xb2\xbd\x77\x74\xaa\x6a\x85\x14\xda\xfd\x68\x56\xe4\xd0\xc2\x9d\xdf\x6e\x79\x1a\x81\xc1\xe9\x88\xf8\x32\xc4\x0f\x3b\x31\x8e",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xa4\x81\x2f\xc5\xc5\x98\x6b\x22\x3c\xac\x70\x06\xdb\x75\xd2\x9c\xbb\x10\xeb\x79\x4d\xff\x66\x40\x92\xbb\xae\xa2\x5d\x6c\x1c\x47",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xa4\xaf\x4b\x7f\x43\xc7\xcb\x05\x23\x4c\x71\xf1\x06\xe0\x41\xfa\x5d\x30\xae\x60\xf0\x42\xee\x80\x93\x7e\xf8\x30\x37\x81\x18\x41",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xab\x06\xad\x7b\x3d\xaa\xe6\x4e\xa8\x9e\x24\xb3\x10\x95\x2e\x86\xdf\x9c\x02\xc8\xef\x36\xd9\x67\xbe\x5e\xa7\x65\x20\x0c\xff\x4d",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 2, .sectors = 0x16}},
   {"\xaf\x3b\x2b\x7b\x82\x2a\xac\x98\x49\x02\x5f\x1b\x97\xd6\x1b\x3b\x73\xab\x00\xd8\xf3\xfc\x07\x5a\xe2\xfa\x63\xad\x56\x4b\x8d\xb0",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xb2\x98\x09\x47\xe2\xa5\x4a\xdf\xdb\xc8\xbb\xd3\x44\x25\x19\xc9\x2a\xb4\xf4\x38\x4f\xda\x67\x00\x7a\xf2\xa0\xa5\x4b\x52\xc2\x45",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_FRAGMENT, .remat = AGX_REMAT_OPAQUE}},
   {"\xb2\xfd\xb7\xb9\x56\xda\x44\x5b\x14\xe0\xf8\x53\x2f\x3e\xb4\x85\x07\x32\x94\x80\x0d\x8e\x27\x52\xad\x35\x47\x28\x7e\x1f\x59\x74",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT,
     .ranges = 7,
     .sectors = 0xff,
     .special = 10,
     .simple = 2,
     .priority = 1}},
   {"\xb6\xce\x9f\xc6\x0f\x17\xcb\x7c\xd2\xa4\x16\x66\x28\x6e\xcd\x5e\xcc\x7a\xc8\xab\xef\x1a\xd5\x4b\x05\x37\x01\xca\xc7\x55\xf0\x0c",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xb7\x24\xec\x28\x71\xdf\xd3\x6c\xd2\x4d\x78\x94\x56\x35\xfc\x85\x3c\xd1\xd7\xf9\xaa\x9d\x16\x4b\x7f\x86\xb8\x0a\x0e\xb9\xfa\x3f",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xb8\xda\x3b\x39\xf7\x94\x4c\x7a\xe4\xfc\x1d\x0d\xce\x38\x23\xe2\xbc\x1d\xc8\x01\x59\xa3\x3b\x96\xdf\x8e\xa2\x31\xb3\x67\xb4\xcc",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xbb\x5d\x2a\xf9\xd3\x4f\xe5\x46\x8c\x47\x4b\x6a\x45\x79\xa5\x23\xf7\x01\x07\x02\x43\x4b\x08\x6e\xf6\x47\xbe\x7d\x60\x1f\x03\x19",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xbc\x49\x70\xa7\x44\x39\xcb\x88\x9d\xdc\x45\x98\x67\x90\xdc\x2b\x5d\x24\xde\x9f\x7e\x52\x37\xf7\x13\x99\x9c\x23\x32\xfb\xc6\xc2",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xc2\x88\xd6\x0b\xcc\xba\x43\x68\xb8\x11\x59\x25\x65\xf7\x27\xc4\x0b\xa8\x7a\x35\x16\xc9\xfe\x30\xba\x61\xf5\x51\x7d\x5e\x29\xdd",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .ranges = 0, .sectors = 0x16}},
   {"\xc4\xeb\xf8\xdd\x62\xb3\x47\x8c\xae\x52\x9a\x3c\xb8\x39\x8e\xb3\x80\xa3\xfc\xaf\xaa\x07\x7d\x78\x31\x94\xc6\xfe\xcc\x76\xda\xcf",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xc5\x2d\xb2\xcc\x3c\x62\x29\x09\x78\x74\xea\x02\x4d\x4c\x7d\xb7\x98\x9f\x74\xaf\x6c\xd1\x5f\x45\xb3\xa5\x4f\x21\xea\xfb\x3f\x4a",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xc8\x7e\x0e\x8c\x62\x4c\xe5\x03\xe9\x3c\x77\x74\x7d\x83\xbd\x31\xde\x4d\x64\x3d\x7c\x71\x2f\xa1\x71\x54\x7d\x6d\xb0\x26\xec\x10",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xc8\xaa\x40\x7b\x51\xfe\xfd\xcb\x08\x74\x44\x32\x72\x07\xb8\x60\xa6\xa9\xd4\xbf\x67\x8d\xa1\x59\xc5\x16\x80\x87\x8c\x9d\xea\x4e",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT,
     .ranges = 6,
     .sectors = 0xff,
     .special = 10,
     .simple = 2,
     .priority = 1}},
   {"\xc9\x82\x27\x0f\xa7\x23\x0c\xe3\xe6\x80\x61\x9b\xb5\xb0\xbe\xa7\x74\x7f\xe0\x53\x1e\xca\x26\xa3\xb9\xb3\x82\x79\x9a\x2f\x59\xc0",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xcb\xd2\x87\x8a\xff\x31\x39\xd1\xfc\xf2\x75\x56\xe0\x80\xa4\x01\x8b\xdf\xa2\xbc\x4c\xe2\xa7\xe7\x2e\x8d\xe6\xbf\x8b\xb5\xa1\x62",
    MESA_SHADER_FRAGMENT,
    {.kind = AGX_PROFILE_FRAGMENT, .remat = AGX_REMAT_OPAQUE}},
   {"\xce\x7f\xff\x99\x4c\x29\xd0\x6f\xa5\xd5\x4e\xb9\xee\xa6\x1d\x33\xb1\x7f\x48\xdc\x14\x8d\x09\xd3\x2a\x9c\xf2\x12\xc8\x88\xc6\x78",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT, .remat = AGX_REMAT_LIGHTS_C}},
   {"\xce\xa1\xe1\x2b\x2e\x51\x3c\x05\x0b\x72\x66\xdc\xac\x78\x36\x6f\x6d\xe9\xd3\x55\xf1\x5e\xb3\x93\x5b\x3a\x53\xc8\x47\x9c\xb4\x00",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_LIGHT,
     .remat = AGX_REMAT_LIGHTS_B,
     .special = 10,
     .simple = 2,
     .priority = 1}},
   {"\xce\xaf\x0f\xf8\x85\x4a\x19\x72\x18\xd7\x34\xdd\x47\x75\xef\x70\xe0\x91\xac\xfe\x0c\xee\x06\xb8\x46\x1a\xa4\xab\x49\x7c\x1c\x23",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_RAY3,
     .remat = AGX_REMAT_RAY3,
     .special = 8,
     .simple = 2,
     .priority = 12}},
   {"\xcf\x97\xb4\xd9\xdb\xd8\x62\xfa\x02\x0e\x6b\xec\xc7\x44\x7d\x59\xec\x8c\x21\x71\x3f\xe8\x0a\xa8\x92\xd4\x2c\x3b\x7d\x24\xe3\x86",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xd1\x58\x4e\xc2\x7a\xd3\x25\x3f\x55\x31\x16\x5f\xa7\xa8\x5d\xf7\x0d\x78\x25\x90\x62\xf7\x18\x06\x5b\x37\xcf\xe2\xd7\xa9\xbc\x66",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xd2\x2a\x2c\x3e\xc9\xd0\x7c\x51\xb4\x59\x30\x77\xf8\xf5\x31\x02\x97\xa3\xf5\x4b\x94\xd1\xf7\x40\x2e\xfb\x48\x18\x4c\x00\x76\x2f",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xd3\xb7\xdc\x7a\x29\xc4\xa0\x5e\xeb\xf6\xbc\x46\x8e\x83\x00\xfc\x52\x28\x62\x27\x1e\x06\x8f\x6a\xf2\x25\x19\x07\x81\xea\xe2\x28",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xd6\xf1\x0a\x43\x4d\xae\xf5\x5d\xed\x6c\xd6\x24\xaa\xb1\x31\x75\x32\x3f\x25\x5f\x35\x63\x15\x17\x79\x33\x31\xb8\xfb\xbe\xea\xfc",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xde\x24\xdc\x6f\xc1\x68\x31\xef\x38\xf4\xc1\x0f\x5c\x0f\x62\xdf\xae\x14\xce\x0b\x74\xe6\xe6\x2a\x4b\x30\x9a\xec\xf7\xd7\xdf\x38",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xe1\x2d\x5b\xac\x1a\x4d\x9d\x95\x6f\x33\xbf\xae\xd2\x3e\x45\x3c\xf7\x85\x74\x96\x2e\xa6\x93\x84\x99\xe2\xc4\x35\x11\x14\xf6\x11",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xe1\x32\x05\x58\xe5\x1d\x93\x0f\x8e\xfb\x73\x06\x74\xc5\xbb\xb1\x4e\x45\x91\xef\xff\xb1\x8a\x2e\x15\xe4\x8d\xd2\x2b\x8a\xf3\xb1",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xe6\xa6\x4e\xc7\x72\x6e\x09\xcd\xd8\xb4\xb8\x06\xc3\x9f\x94\x02\xd6\x9e\xc1\x5c\xbc\xf4\x47\x66\xd9\xbd\xb0\x7a\x86\x27\xb2\xf8",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xe8\x0a\x42\xa6\x64\xfb\x0d\x6d\x41\xea\x96\xcb\xc4\xfc\xd1\xcb\x1f\xa6\xa0\x3d\x1c\x75\x8f\x8d\xc8\x99\xb9\xe1\x9d\x0b\x94\x87",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xea\x0a\xd6\x7c\xdd\x0a\x25\xec\x91\x49\x57\x13\x3a\x3a\xf6\xa8\xff\x17\xa5\x27\xbd\xa8\x95\x4c\xbf\x2a\x68\x97\x95\x8f\xa1\x08",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xf1\x4e\xd2\x16\x48\x7e\x7e\xb1\xed\x05\xd6\xb4\xea\xcd\x02\x52\xe5\x9e\xdc\x5e\xd2\xab\x36\x2f\x12\xeb\xaa\x0e\xc1\xea\x02\x64",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xfb\x62\x9d\x48\x3f\x6c\x8d\x7f\xee\x10\x83\xbf\xa6\xad\xde\xf2\x7a\xe5\x84\x61\x68\x20\x71\x7d\xa5\xe6\xa0\xd0\x01\xf4\x51\xc0",
    MESA_SHADER_VERTEX,
    {.kind = AGX_PROFILE_VERTEX}},
   {"\xfb\x7b\xc8\xe9\x96\xab\xc0\x8e\xb4\xc0\xf4\xa2\x5c\xad\xfb\x6b\xa0\xf6\xc8\x93\x01\xf7\x21\x07\xd7\xde\x04\xaf\x8f\x2d\x9c\x29",
    MESA_SHADER_COMPUTE,
    {.kind = AGX_PROFILE_FOG, .special = 10, .simple = 2, .priority = 12}},
};

const struct agx_shader_profile *
agx_shader_profile(const nir_shader *nir)
{
   static const struct agx_shader_profile normal = {0};
   if (!nir || nir->info.internal ||
       nir->info.hash_type != SHADER_INFO_HASH_TYPE_RAW)
      return &normal;
   unsigned lo = 0, hi = ARRAY_SIZE(profiles);
   while (lo < hi) {
      unsigned i = lo + (hi - lo) / 2;
      int cmp = memcmp(nir->info.source_blake3, profiles[i].digest, 32);
      if (!cmp)
         return nir->info.stage == profiles[i].stage ? &profiles[i].policy
                                                     : &normal;
      if (cmp < 0)
         hi = i;
      else
         lo = i + 1;
   }
   return &normal;
}

/* The 128-byte records use an already selected
 * safe base or explicit per-use bounds operations after each raw load.
 * Keep the original per-use checks, including the independent W check.
 * Read only adjacent fields with the same SSA address and access flags.
 * The later read must be safe to speculate in the same loop iteration. */
static bool
fog_load(const nir_intrinsic_instr *intr)
{
   const unsigned safe =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;
   return intr->intrinsic == nir_intrinsic_load_agx &&
          intr->def.bit_size == 32 &&
          nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT &&
          !nir_intrinsic_sign_extend(intr) &&
          (nir_intrinsic_access(intr) & ACCESS_ROBUST_PER_ELEMENT) &&
          (nir_intrinsic_access(intr) & safe) == safe &&
          !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) &&
          (nir_intrinsic_base(intr) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) ==
             AGX_NIR_MEMORY_INDEX_BYTES;
}

bool
agx_pair_fog_loads(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_function_impl(other, nir) {
      if (other != impl)
         nir_no_progress(other);
   }
   nir_metadata_require(impl,
                        nir_metadata_dominance | nir_metadata_block_index);
   nir_intrinsic_instr *loads[128];
   unsigned n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             fog_load(nir_instr_as_intrinsic(instr)) && n < ARRAY_SIZE(loads))
            loads[n++] = nir_instr_as_intrinsic(instr);
      }
   }

   bool progress = false;
   for (unsigned i = 0; i < n; ++i) {
      nir_intrinsic_instr *a = loads[i];
      if (!a)
         continue;
      unsigned first_offset =
         nir_intrinsic_base(a) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT;
      if (first_offset != 60 && first_offset != 16 && first_offset != 68)
         continue;
      nir_cf_node *loop = a->instr.block->cf_node.parent;
      while (loop && loop->type != nir_cf_node_loop)
         loop = loop->parent;
      if (!loop)
         continue;
      for (unsigned j = i + 1; j < n; ++j) {
         nir_intrinsic_instr *b = loads[j];
         if (!b || a->src[0].ssa != b->src[0].ssa ||
             a->src[1].ssa != b->src[1].ssa ||
             nir_intrinsic_access(a) != nir_intrinsic_access(b))
            continue;
         unsigned off =
            nir_intrinsic_base(b) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT;
         bool reverse = first_offset == 60;
         unsigned width = first_offset == 68 ? 2 : 4;
         nir_intrinsic_instr *lo = reverse ? b : a;
         nir_intrinsic_instr *hi = reverse ? a : b;
         const unsigned expected =
            reverse ? 48 : first_offset + (width - 1) * 4;
         if (off != expected || lo->def.num_components != width - 1 ||
             hi->def.num_components != 1 ||
             !nir_block_dominates(a->instr.block, b->instr.block))
            continue;
         nir_cf_node *parent = b->instr.block->cf_node.parent;
         while (parent && parent->type != nir_cf_node_loop)
            parent = parent->parent;
         if (parent != loop)
            continue;
         nir_builder build = nir_builder_at(nir_before_instr(&a->instr));
         nir_def *v = nir_load_agx(
            &build, width, 32, a->src[0].ssa, a->src[1].ssa,
            .access = nir_intrinsic_access(a), .base = nir_intrinsic_base(lo),
            .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
         nir_def_rewrite_uses(&lo->def, nir_trim_vector(&build, v, width - 1));
         nir_def_rewrite_uses(&hi->def, nir_channel(&build, v, width - 1));
         nir_instr_remove(&b->instr);
         nir_instr_remove(&a->instr);
         loads[i] = loads[j] = NULL;
         progress = true;
         break;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* The driver can issue a separate
 * address per lane. Only the equality path advances the list and updates
 * private accumulators. A waiting lane leaves the entire state unchanged.
 * The selected index is only used as a record offset in that path.
 */
/* For linked light lists the record offset is a zero-based 11-bit
 * field times 128. Neither signed nor unsigned overflow is possible
 * for any byte in that record. */
static nir_def *
light_record_index(nir_intrinsic_instr *l, unsigned *byte)
{
   if (l->intrinsic != nir_intrinsic_load_agx ||
       !(nir_intrinsic_access(l) & ACCESS_IN_BOUNDS) ||
       (nir_intrinsic_base(l) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) !=
          AGX_NIR_MEMORY_INDEX_BYTES)
      return NULL;
   unsigned off = nir_intrinsic_base(l) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT;
   nir_def *x = l->src[1].ssa;
   if (x->bit_size != 32 || x->num_components != 1 ||
       nir_def_instr(x)->type != nir_instr_type_alu)
      return NULL;
   nir_alu_instr *a = nir_def_as_alu(x);
   if (a->op == nir_op_iadd) {
      unsigned i = nir_src_is_const(a->src[0].src) ? 0 : 1;
      if (!nir_src_is_const(a->src[i].src) ||
          nir_alu_src_as_uint(a->src[i]) >= 128)
         return NULL;
      off += nir_alu_src_as_uint(a->src[i]);
      x = a->src[1 - i].src.ssa;
      if (x->num_components != 1 ||
          nir_def_instr(x)->type != nir_instr_type_alu)
         return NULL;
      a = nir_def_as_alu(x);
   }
   if (a->op != nir_op_ishl || !nir_src_is_const(a->src[1].src) ||
       nir_alu_src_as_uint(a->src[1]) != 7 ||
       off + 4 * l->def.num_components > 128)
      return NULL;
   nir_def *v = a->src[0].src.ssa;
   if (v->num_components != 1 || nir_def_instr(v)->type != nir_instr_type_alu)
      return NULL;
   nir_alu_instr *b = nir_def_as_alu(v);
   if (b->op != nir_op_ubfe || !nir_src_is_const(b->src[2].src) ||
       nir_alu_src_as_uint(b->src[2]) != 11)
      return NULL;
   *byte = off;
   return x;
}

static bool
pair_light_fields(nir_shader *nir, unsigned mask)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl,
                        nir_metadata_dominance | nir_metadata_block_index);
   nir_intrinsic_instr *loads[192];
   unsigned n = 0;
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(I, block) {
         if (I->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *l = nir_instr_as_intrinsic(I);
         unsigned byte = 0;
         nir_def *idx = light_record_index(l, &byte);
         if (!idx)
            continue;
         if (idx != l->src[1].ssa || nir_intrinsic_sign_extend(l)) {
            nir_src_rewrite(&l->src[1], idx);
            nir_intrinsic_set_base(
               l, AGX_NIR_MEMORY_INDEX_BYTES |
                     (byte << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT));
            nir_intrinsic_set_sign_extend(l, false);
            progress = true;
         }
         if (fog_load(l) && n < ARRAY_SIZE(loads))
            loads[n++] = l;
      }
   }

   for (unsigned i = 0; i < n; ++i) {
      nir_intrinsic_instr *a = loads[i];
      if (!a)
         continue;
      unsigned first =
         nir_intrinsic_base(a) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT;
      nir_cf_node *loop = a->instr.block->cf_node.parent;
      while (loop && loop->type != nir_cf_node_loop)
         loop = loop->parent;
      if (!loop)
         continue;
      for (unsigned j = i + 1; j < n; ++j) {
         nir_intrinsic_instr *b = loads[j];
         if (!b || a->src[0].ssa != b->src[0].ssa ||
             a->src[1].ssa != b->src[1].ssa ||
             nir_intrinsic_access(a) != nir_intrinsic_access(b))
            continue;
         unsigned off =
            nir_intrinsic_base(b) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT;
         nir_intrinsic_instr *lo = first < off ? a : b,
                             *hi = first < off ? b : a;
         unsigned width = lo->def.num_components + 1;
         unsigned start = MIN2(first, off);
         if ((width != 4 && width != 2) || hi->def.num_components != 1 ||
             start % (4 * width) ||
             start + (width - 1) * 4 != MAX2(first, off) || start >= 128 ||
             !(mask & (1u << (start / 16))) ||
             !nir_block_dominates(a->instr.block, b->instr.block))
            continue;
         nir_cf_node *parent = b->instr.block->cf_node.parent;
         while (parent && parent->type != nir_cf_node_loop)
            parent = parent->parent;
         if (parent != loop)
            continue;
         nir_builder build = nir_builder_at(nir_before_instr(&a->instr));
         nir_def *v = nir_load_agx(
            &build, width, 32, a->src[0].ssa, a->src[1].ssa,
            .access = nir_intrinsic_access(a), .base = nir_intrinsic_base(lo),
            .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
         nir_def_rewrite_uses(&lo->def, nir_trim_vector(&build, v, width - 1));
         nir_def_rewrite_uses(&hi->def, nir_channel(&build, v, width - 1));
         nir_instr_remove(&b->instr);
         nir_instr_remove(&a->instr);
         loads[i] = loads[j] = NULL;
         progress = true;
         break;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* For k within one 128-byte record and x at most 2047 * 128,
 * x + k < L iff k < usub_sat(L,x). Reuse each limit separately.
 */
static bool
share_record_bounds(nir_shader *nir, unsigned mode)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl,
                        nir_metadata_dominance | nir_metadata_block_index);
   struct {
      nir_def *root, *limit, *room;
   } available[96];
   unsigned n = 0;
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(I, block) {
         if (I->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *op = nir_instr_as_alu(I);
         bool ult = op->op == nir_op_ult;
         bool end = op->op == nir_op_bounds_agx;
         bool lt = op->op == nir_op_bounds_lt_agx;
         if ((!ult && !end && !lt) || op->def.num_components != 1 ||
             !(mode & (ult   ? 1
                       : end ? 2
                             : 4)))
            continue;
         nir_def *at = op->src[ult ? 0 : 1].src.ssa;
         nir_def *limit = op->src[ult ? 1 : 2].src.ssa;
         if (limit->num_components != 1 || limit->bit_size != 32 ||
             at->num_components != 1 || at->bit_size != 32 ||
             (!ult && op->def.bit_size != 32))
            continue;
         unsigned add = 0;
         if (end) {
            if (!nir_src_is_const(op->src[1].src) ||
                nir_def_instr(limit)->type != nir_instr_type_alu)
               continue;
            unsigned size = nir_alu_src_as_uint(op->src[1]);
            nir_alu_instr *sub = nir_def_as_alu(limit);
            if (!size || size > 128 || sub->op != nir_op_usub_sat)
               continue;
            add = size - 1;
            at = sub->src[1].src.ssa;
            limit = sub->src[0].src.ssa;
         }
         if (at->num_components != 1 || limit->num_components != 1 ||
             nir_def_instr(at)->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *a = nir_def_as_alu(at);
         if (a->op == nir_op_iadd) {
            unsigned j = nir_src_is_const(a->src[0].src) ? 0 : 1;
            if (!nir_src_is_const(a->src[j].src) ||
                nir_alu_src_as_uint(a->src[j]) >= 128)
               continue;
            add += nir_alu_src_as_uint(a->src[j]);
            at = a->src[1 - j].src.ssa;
            if (at->num_components != 1 ||
                nir_def_instr(at)->type != nir_instr_type_alu)
               continue;
            a = nir_def_as_alu(at);
         }
         if (add >= 128 || a->op != nir_op_ishl ||
             !nir_src_is_const(a->src[1].src) ||
             nir_alu_src_as_uint(a->src[1]) != 7)
            continue;
         nir_def *val = a->src[0].src.ssa;
         if (val->num_components != 1 ||
             nir_def_instr(val)->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *extract = nir_def_as_alu(val);
         if (extract->op != nir_op_ubfe ||
             !nir_src_is_const(extract->src[2].src) ||
             nir_alu_src_as_uint(extract->src[2]) != 11)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(I));
         nir_def *room = NULL;
         for (unsigned j = 0; j < n; ++j) {
            if (available[j].root == at && available[j].limit == limit &&
                nir_block_dominates(nir_def_block(available[j].room), block)) {
               room = available[j].room;
               break;
            }
         }
         if (!room) {
            if (n >= ARRAY_SIZE(available))
               continue;
            room = nir_usub_sat(&b, limit, at);
            available[n].room = room;
            available[n].root = at;
            available[n++].limit = limit;
         }
         nir_def *k = nir_imm_int(&b, add);
         nir_def *result =
            ult ? nir_ult(&b, k, room)
                : nir_bounds_lt_agx(
                     &b,
                     nir_channel(&b, op->src[0].src.ssa, op->src[0].swizzle[0]),
                     k, room);
         nir_def_rewrite_uses(&op->def, result);
         nir_instr_remove(I);
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* The election must disappear with the broadcast. In particular, no
 * later operation may observe the active mask of the old iteration.
 */
static bool
private_election(nir_intrinsic_instr *pick)
{
   nir_def *index = pick->src[1].ssa;
   if (!nir_def_is_alu(index) || nir_def_as_alu(index)->op != nir_op_ufind_msb)
      return false;

   nir_alu_instr *elect = nir_def_as_alu(index);
   nir_def *mask = elect->src[0].src.ssa;
   if (!nir_def_is_intrinsic(mask) ||
       nir_def_as_intrinsic(mask)->intrinsic != nir_intrinsic_ballot ||
       nir_def_instr(mask)->block != pick->instr.block)
      return false;

   nir_def *predicate = nir_def_as_intrinsic(mask)->src[0].ssa;
   if (!nir_def_is_alu(predicate))
      return false;
   nir_alu_instr *first = nir_def_as_alu(predicate);
   if (first->op != nir_op_ieq || !nir_src_is_const(first->src[1].src) ||
       nir_src_as_uint(first->src[1].src) != 0)
      return false;
   nir_def *lane = first->src[0].src.ssa;
   if (!nir_def_is_intrinsic(lane) ||
       nir_def_as_intrinsic(lane)->intrinsic !=
          nir_intrinsic_load_active_subgroup_invocation_agx ||
       nir_def_instr(lane)->block != pick->instr.block)
      return false;

   /* Each edge above accounts for the only use of its input, including
    * control-flow uses. No observer of the old mask may survive. */
   return list_is_singular(&lane->uses) && list_is_singular(&predicate->uses) &&
          list_is_singular(&mask->uses) && list_is_singular(&index->uses);
}

/* Require the single back edge to feed each header phi from a merge
 * whose skipped arm returns exactly that phi. A nonempty skipped arm,
 * an extra continue edge or a changed accumulator breaks the proof.
 */
static bool
preserves_skipped_lanes(nir_loop *loop, nir_if *test)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_block *tail = nir_loop_last_block(loop);
   nir_block *join = nir_cf_node_as_block(nir_cf_node_next(&test->cf_node));
   nir_block *skip = nir_if_first_else_block(test);
   if (nir_loop_has_continue_construct(loop) ||
       nir_block_num_preds(header) != 2 || tail->successors[0] != header ||
       tail->successors[1])
      return false;

   nir_foreach_phi(phi, header) {
      nir_def *next = nir_phi_get_src_from_block(phi, tail)->src.ssa;
      if (!nir_def_is_phi(next) || nir_def_instr(next)->block != join ||
          nir_phi_get_src_from_block(nir_def_as_phi(next), skip)->src.ssa !=
             &phi->def)
         return false;
   }
   return true;
}

/* These modules elect one list index and defer lanes with other indices.
 * In the unmatched lanes the loop carries all state unchanged. Within a
 * match the broadcast and the local index agree. With no cross-lane use of
 * the accumulator, each lane can instead take its own next step. Check for
 * exactly the expected users, read-only loads and explicit texture LOD.
 */
static bool
can_advance_light_list(nir_intrinsic_instr *pick)
{
   nir_block *header = pick->instr.block;
   nir_cf_node *node = header->cf_node.parent;
   nir_if *test = nir_block_get_following_if(header);
   if (!test || node->type != nir_cf_node_loop ||
       nir_loop_first_block(nir_cf_node_as_loop(node)) != header ||
       nir_if_first_else_block(test) != nir_if_last_else_block(test) ||
       !exec_list_is_empty(&nir_if_first_else_block(test)->instr_list) ||
       !private_election(pick) ||
       !preserves_skipped_lanes(nir_cf_node_as_loop(node), test))
      return false;

   nir_def *own = pick->src[0].ssa;
   nir_def *cond = test->condition.ssa;
   if (own->bit_size != 32 || own->num_components != 1 ||
       nir_def_instr(cond)->type != nir_instr_type_alu ||
       nir_def_instr(own)->type != nir_instr_type_alu ||
       (nir_def_as_alu(own)->op != nir_op_bounds_lt_agx &&
        nir_def_as_alu(own)->op != nir_op_ubfe))
      return false;
   nir_alu_instr *eq = nir_def_as_alu(cond);
   if (eq->op != nir_op_ieq || eq->src[0].src.ssa != own ||
       eq->src[1].src.ssa != &pick->def || !nir_def_only_used_by_if(cond))
      return false;

   unsigned users = 0;
   nir_foreach_use_including_if(use, &pick->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *u = nir_src_use_instr(use);
      if (u != &eq->instr) {
         if (u->block != nir_if_first_then_block(test) ||
             u->type != nir_instr_type_alu ||
             nir_instr_as_alu(u)->op != nir_op_ishl ||
             use != &nir_instr_as_alu(u)->src[0].src)
            return false;
      }
      ++users;
   }
   if (users != 2)
      return false;

   unsigned reads = 0, tex = 0, ballots = 0, lanes = 0;
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(I, block) {
         if (I == &pick->instr)
            continue;
         if (I->type == nir_instr_type_tex) {
            nir_tex_instr *t = nir_instr_as_tex(I);
            if (t->op != nir_texop_txl)
               return false;
            for (unsigned i = 0; i < t->num_srcs; ++i) {
               if (t->src[i].src_type == nir_tex_src_backend1)
                  continue;
               nir_instr *v = nir_def_instr(t->src[i].src.ssa);
               if (v->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(v)->intrinsic !=
                      nir_intrinsic_load_preamble)
                  return false;
            }
            ++tex;
         } else if (I->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(I);
            switch (in->intrinsic) {
            case nir_intrinsic_load_agx:
               if (!(nir_intrinsic_access(in) & ACCESS_NON_WRITEABLE) ||
                   (nir_intrinsic_access(in) & ACCESS_VOLATILE))
                  return false;
               ++reads;
               break;
            case nir_intrinsic_load_preamble:
               break;
            case nir_intrinsic_ballot:
               ++ballots;
               break;
            case nir_intrinsic_load_active_subgroup_invocation_agx:
               ++lanes;
               break;
            default:
               return false;
            }
         } else if (I->type != nir_instr_type_alu &&
                    I->type != nir_instr_type_load_const &&
                    I->type != nir_instr_type_phi &&
                    I->type != nir_instr_type_jump) {
            return false;
         }
      }
   }
   return ballots == 1 && lanes == 1 &&
          ((reads == 9 && tex == 1) || (reads >= 10 && reads <= 24 && tex == 2));
}

static bool
advance_light_lists(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *picks[6];
   unsigned count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(I, block) {
         if (I->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *pick = nir_instr_as_intrinsic(I);
         if (pick->intrinsic != nir_intrinsic_read_invocation)
            continue;
         if (count == ARRAY_SIZE(picks) || !can_advance_light_list(pick))
            return false;
         picks[count++] = pick;
      }
   }
   if (!count)
      return false;

   for (unsigned i = 0; i < count; ++i) {
      nir_intrinsic_instr *pick = picks[i];
      nir_if *test = nir_block_get_following_if(pick->instr.block);
      nir_builder b = nir_builder_at(nir_before_instr(&pick->instr));
      nir_src_rewrite(&test->condition, nir_imm_true(&b));
      nir_def_rewrite_uses(&pick->def, pick->src[0].ssa);
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/* Screen full 48-byte reads. Retain original offsets and per-component
 * checks on every lane where the complete record may not fit. */
static bool
row_check_triple(nir_intrinsic_instr *first)
{
   nir_intrinsic_instr *load[3] = {first};
   nir_alu_instr *check[12] = {0}, *rem[3] = {0};
   nir_def *root = first->src[1].ssa;
   if (root->bit_size != 32 || root->num_components != 1)
      return false;
   for (unsigned i = 0; i < 3; ++i) {
      if (i) {
         nir_instr *p = nir_instr_next(&load[i - 1]->instr);
         while (p && (p->type == nir_instr_type_load_const ||
                      p->type == nir_instr_type_alu))
            p = nir_instr_next(p);
         if (!p || p->type != nir_instr_type_intrinsic)
            return false;
         load[i] = nir_instr_as_intrinsic(p);
      }
      nir_intrinsic_instr *l = load[i];
      const unsigned req = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE | ACCESS_ROBUST_PER_COMPONENT;
      if (l->intrinsic != nir_intrinsic_load_agx ||
          l->def.num_components != 4 || l->def.bit_size != 32 ||
          l->src[0].ssa != first->src[0].ssa ||
          (nir_intrinsic_access(l) & req) != req ||
          nir_intrinsic_access(l) & ACCESS_VOLATILE ||
          nir_intrinsic_base(l) != nir_intrinsic_base(first) ||
          nir_intrinsic_format(l) != PIPE_FORMAT_R32_UINT ||
          nir_intrinsic_sign_extend(l))
         return false;
      nir_def *index = l->src[1].ssa;
      if (i) {
         if (nir_def_instr(index)->type != nir_instr_type_alu)
            return false;
         nir_alu_instr *add = nir_def_as_alu(index);
         if (!add || add->op != nir_op_iadd || index->bit_size != 32 ||
             index->num_components != 1 || add->src[0].src.ssa != root ||
             !nir_src_is_const(add->src[1].src) ||
             nir_alu_src_as_uint(add->src[1]) != 16 * i)
            return false;
      }
      nir_instr *next = nir_instr_next(&l->instr);
      if (!next || next->type != nir_instr_type_alu)
         return false;
      rem[i] = nir_instr_as_alu(next);
      if (rem[i]->op != nir_op_usub_sat || rem[i]->def.bit_size != 32 ||
          rem[i]->def.num_components != 1 || rem[i]->src[1].src.ssa != index ||
          rem[i]->src[0].src.ssa != rem[0]->src[0].src.ssa ||
          rem[i]->src[0].swizzle[0] != rem[0]->src[0].swizzle[0])
         return false;
      unsigned lanes = 0;
      nir_foreach_use(use, &l->def) {
         if (nir_src_is_if(use))
            return false;
         nir_instr *u = nir_src_use_instr(use);
         if (u->type != nir_instr_type_alu)
            return false;
         nir_alu_instr *c = nir_instr_as_alu(u);
         if (c->op != nir_op_bounds_agx || c->def.num_components != 1 ||
             use != &c->src[0].src || c->src[2].src.ssa != &rem[i]->def ||
             !nir_src_is_const(c->src[1].src))
            return false;
         unsigned j = c->src[0].swizzle[0];
         if (j >= 4 || nir_alu_src_as_uint(c->src[1]) != 4 * (j + 1) ||
             check[4 * i + j])
            return false;
         check[4 * i + j] = c;
         ++lanes;
      }
      if (lanes != 4)
         return false;
   }

   nir_builder b = nir_builder_at(nir_after_instr(&rem[0]->instr));
   nir_def *index[3] = {root};
   for (unsigned i = 1; i < 3; ++i) {
      index[i] = nir_iadd_imm(&b, root, 16 * i);
      nir_src_rewrite(&load[i]->src[1], index[i]);
      nir_instr_move(b.cursor, &load[i]->instr);
      b.cursor = nir_after_instr(&load[i]->instr);
   }
   nir_def *value[12], *bounded[12];
   for (unsigned i = 0; i < 12; ++i)
      value[i] = nir_channel(&b, &load[i / 4]->def, i % 4);

   /* With a full 48 bytes remaining, neither index addition can wrap.
    * Otherwise evaluate each original component bound, including wrap. */
   nir_if *partial = nir_push_if(&b, nir_ult_imm(&b, &rem[0]->def, 48));
   nir_def *size =
      nir_channel(&b, rem[0]->src[0].src.ssa, rem[0]->src[0].swizzle[0]);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *avail = i ? nir_usub_sat(&b, size, index[i]) : &rem[0]->def;
      for (unsigned j = 0; j < 4; ++j)
         bounded[4 * i + j] = nir_bounds_agx(
            &b, value[4 * i + j], nir_imm_int(&b, 4 * (j + 1)), avail);
   }
   nir_pop_if(&b, partial);
   for (unsigned i = 0; i < 12; ++i) {
      nir_def *result = nir_if_phi(&b, bounded[i], value[i]);
      nir_def_rewrite_uses(&check[i]->def, result);
      nir_instr_remove(&check[i]->instr);
   }
   return true;
}

/* The outer test is the disjunction of the four face tests. If none
 * pass, all four inner phis select the very same fallback as the outer
 * phis. Keep each original arm and move private preparation next to it. */
static bool
remove_redundant_face_test(nir_shader *nir, unsigned ahead)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(pre, impl) {
      nir_if *gate = nir_block_get_following_if(pre);
      if (!gate || !nir_cf_list_is_empty_block(&gate->else_list))
         continue;
      nir_block *b = nir_if_first_then_block(gate);
      nir_if *face[4];
      nir_block *end[4];
      unsigned count = 0;
      for (; count < 4; ++count) {
         nir_if *f = nir_block_get_following_if(b);
         if (!f || !nir_cf_list_is_empty_block(&f->else_list) ||
             nir_if_first_then_block(f) != nir_if_last_then_block(f))
            break;
         face[count] = f;
         b = end[count] = nir_cf_node_as_block(nir_cf_node_next(&f->cf_node));
      }
      if (count != 4 || b != nir_if_last_then_block(gate))
         continue;
      nir_def *any = gate->condition.ssa;
      for (unsigned i = 3; i > 0; i--) {
         if (!nir_def_is_alu(any) || any->num_components != 1 ||
             any->bit_size != 1)
            return false;
         nir_alu_instr *op = nir_def_as_alu(any);
         if (op->op != nir_op_bcsel ||
             op->src[0].src.ssa != face[i == 1 ? 0 : i]->condition.ssa ||
             !nir_src_is_const(op->src[1].src) ||
             !nir_src_as_bool(op->src[1].src))
            return false;
         any = op->src[2].src.ssa;
      }
      if (any != face[1]->condition.ssa)
         return false;
      /* No memory or side effects crossed by the sinking step. */
      nir_foreach_instr(ins, nir_if_first_then_block(gate)) {
         if (ins->type != nir_instr_type_load_const)
            return false;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_foreach_instr(ins, nir_if_first_then_block(face[i])) {
            if (ins->type != nir_instr_type_load_const &&
                ins->type != nir_instr_type_alu)
               return false;
         }
         nir_foreach_instr(ins, end[i]) {
            if (ins->type != nir_instr_type_phi)
               return false;
         }
      }
      nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&gate->cf_node));
      unsigned mask = 0;
      nir_foreach_phi(phi, after) {
         nir_def *yes = nir_phi_get_src_from_block(phi, b)->src.ssa;
         nir_def *no =
            nir_phi_get_src_from_block(phi, nir_if_last_else_block(gate))
               ->src.ssa;
         if (!nir_def_is_phi(yes))
            return false;
         unsigned i = 0;
         while (i < 4 && nir_def_instr(yes)->block != end[i])
            ++i;
         if (i == 4 || nir_phi_get_src_from_block(
                          nir_def_as_phi(yes), nir_if_last_else_block(face[i]))
                             ->src.ssa != no)
            return false;
         mask |= 1u << i;
      }
      if (mask != 15)
         return false;
      nir_foreach_phi_safe(phi, after) {
         nir_def *yes = nir_phi_get_src_from_block(phi, b)->src.ssa;
         nir_def_replace(&phi->def, yes);
      }
      nir_cf_list body;
      nir_cf_list_extract(&body, &gate->then_list);
      nir_cf_reinsert(&body, nir_before_cf_node(&gate->cf_node));
      nir_cf_node_remove(&gate->cf_node);
      nir_progress(true, impl, nir_metadata_none);
      nir_opt_dce(nir);
      nir_block *start =
         nir_cf_node_as_block(nir_cf_node_prev(&face[0]->cf_node));
      for (int j = 3; j > 0; --j) {
         unsigned slot = j;
         while (slot && !(ahead & (1u << (slot - 1))))
            slot--;
         if (!slot)
            continue;
         nir_block *dest =
            nir_cf_node_as_block(nir_cf_node_prev(&face[slot]->cf_node));
         nir_foreach_instr_reverse_safe(ins, start) {
            if (ins->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *ld = nir_instr_as_intrinsic(ins);
               const unsigned required = ACCESS_NON_WRITEABLE |
                                         ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE;
               if (ld->intrinsic != nir_intrinsic_load_agx ||
                   (nir_intrinsic_access(ld) & required) != required)
                  break;
            } else if (ins->type != nir_instr_type_alu)
               continue;
            bool local = true;
            nir_foreach_use_including_if(use, nir_instr_def(ins)) {
               if (nir_src_is_if(use)) {
                  local &= nir_src_use_if(use) == face[j];
               } else {
                  nir_instr *user = nir_src_use_instr(use);
                  local &= user->type != nir_instr_type_phi &&
                           (user->block == dest ||
                            user->block == nir_if_first_then_block(face[j]));
               }
            }
            if (local)
               nir_instr_move(nir_after_phis(dest), ins);
         }
      }
      return nir_progress(true, impl, nir_metadata_control_flow);
   }
   return false;
}

static bool
combine_face_exits(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_loop(loop, impl)
   {
      nir_block *head = nir_loop_first_block(loop);
      nir_if *hit = nir_block_get_following_if(head);
      if (!hit || nir_loop_has_continue_construct(loop))
         continue;
      nir_block *mid = nir_cf_node_as_block(nir_cf_node_next(&hit->cf_node));
      nir_if *limit = nir_block_get_following_if(mid);
      if (!limit || nir_cf_node_next(&limit->cf_node) !=
                       &nir_loop_last_block(loop)->cf_node)
         continue;
      nir_block *x = nir_if_first_then_block(hit),
                *y = nir_if_first_then_block(limit);
      if (x != nir_if_last_then_block(hit) ||
          y != nir_if_last_then_block(limit) ||
          !nir_cf_list_is_empty_block(&hit->else_list) ||
          !nir_cf_list_is_empty_block(&limit->else_list) ||
          !nir_block_ends_in_break(x) || !nir_block_ends_in_break(y) ||
          !exec_list_is_singular(&x->instr_list) ||
          !exec_list_is_singular(&y->instr_list))
         continue;
      nir_foreach_instr(I, mid) {
         if (I->type != nir_instr_type_alu ||
             (nir_instr_as_alu(I)->op != nir_op_iadd &&
              nir_instr_as_alu(I)->op != nir_op_ige))
            return false;
      }
      nir_block *exit = nir_loop_successor_block(loop);
      if (nir_block_num_preds(exit) != 2)
         return false;
      b.cursor = nir_before_cf_node(&limit->cf_node);
      nir_foreach_phi_safe(phi, exit) {
         nir_def *a = nir_phi_get_src_from_block(phi, x)->src.ssa;
         nir_def *z = nir_phi_get_src_from_block(phi, y)->src.ssa;
         nir_def_replace(&phi->def, nir_bcsel(&b, hit->condition.ssa, a, z));
      }
      b.cursor = nir_before_cf_node(&limit->cf_node);
      nir_src_rewrite(&limit->condition,
                      nir_ior(&b, hit->condition.ssa, limit->condition.ssa));
      nir_cf_node_remove(&hit->cf_node);
      return nir_progress(true, impl, nir_metadata_none);
   }
   return false;
}

static bool
guard_full_rows(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *q[256];
   unsigned count = 0, changed = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(I, block) {
         if (I->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(I)->intrinsic == nir_intrinsic_load_agx &&
             count < ARRAY_SIZE(q))
            q[count++] = nir_instr_as_intrinsic(I);
      }
   }
   for (unsigned i = 0; i < count; ++i) {
      if (row_check_triple(q[i])) {
         changed++;
         i += 2;
      }
   }
   return nir_progress(changed != 0, impl, nir_metadata_none);
}

void
agx_opt_profile_nir(nir_shader *nir)
{
   const struct agx_shader_profile *profile = agx_shader_profile(nir);
   if ((profile->kind == AGX_PROFILE_LIGHT ||
        profile->kind == AGX_PROFILE_FOG) &&
       advance_light_lists(nir)) {
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_remove_phis);
      NIR_PASS(_, nir, nir_opt_dce);
      nir_divergence_analysis(nir);
      nir_validate_shader(nir, "per-lane lighting");
      unsigned range_mode = profile->ranges, pair_mask = profile->sectors;
      bool checked = range_mode && share_record_bounds(nir, range_mode);
      if ((pair_mask && pair_light_fields(nir, pair_mask)) || checked) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
         nir_divergence_analysis(nir);
         nir_validate_shader(nir, "paired lights");
      }
   }

   if (profile->kind == AGX_PROFILE_FACES) {
      bool progress = combine_face_exits(nir);
      progress |= remove_redundant_face_test(nir, 2);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_dce);
         nir_divergence_analysis(nir);
         nir_validate_shader(nir, "face groups");
      }
   }

   if (profile->kind == AGX_PROFILE_VERTEX && guard_full_rows(nir)) {
      NIR_PASS(_, nir, nir_opt_dce);
      nir_divergence_analysis(nir);
      nir_validate_shader(nir, "full record path");
   }
}
