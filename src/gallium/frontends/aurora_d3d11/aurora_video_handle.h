/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "aurora_dxva_structs.h"

#include <stdbool.h>

/* A handle to \\.\AppleAvd whose driver is ready, with its capabilities, or
 * INVALID_HANDLE_VALUE. shared: it belongs to the process. Give it back with
 * aurora_avd_close(). */
HANDLE aurora_avd_open(AURORA_AVD_CAPS_OUT *caps, bool *shared);
void aurora_avd_close(HANDLE handle, bool shared);

/* Cached capability probe for repeated D3D11 video queries; invalidated on
 * device removal notification (and TTL-bounded when no kept handle watches
 * device removal). */
bool aurora_avd_probe_caps(AURORA_AVD_CAPS_OUT *caps);
