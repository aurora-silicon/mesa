/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

/* Remember each due class until already accepted packed atomics retire. */
static inline unsigned
brl_compute_kick_take_due(unsigned *pending, unsigned due, bool packed_active)
{
   *pending |= due;
   if (packed_active)
      return 0;

   unsigned ready = *pending;
   *pending = 0;
   return ready;
}

struct brl_device;
struct brl_queue;

/* Sets the kicker up for a G17C device whose hk_compute_kick_ms is not 0.
 * Called once the device's queues exist; never fails device creation. */
void brl_compute_kick_init(struct brl_device *dev, unsigned period_ms);

/* Stops and joins the kicker thread, waits for the last kicks and destroys
 * the kick queues and objects. Called before anything else of the device is
 * destroyed. Notes that arrive afterwards change nothing. */
void brl_compute_kick_stop(struct brl_device *dev);

/* Frees the rest. Called once the application's queues are finished, so
 * that no submit thread can be in brl_compute_kick_note. */
void brl_compute_kick_finish(struct brl_device *dev);

/* Called from the queue's submission callback after compute work was
 * submitted to a watched queue, with its timeline value already advanced. */
void brl_compute_kick_note(struct brl_device *dev, struct brl_queue *queue);

/* Guard a single-queue packed global-atomic submission against concurrent
 * kick-queue activation. Returns true when the queue is watched, no kick
 * queue has been activated, and the caller has registered an in-flight
 * packed-atomics submission (which must be paired with
 * brl_compute_kick_pack_atomics_end()). */
bool brl_compute_kick_pack_atomics_begin(struct brl_device *dev,
                                        struct brl_queue *queue);
void brl_compute_kick_pack_atomics_end(struct brl_device *dev,
                                      struct brl_queue *queue,
                                      uint64_t timeline_point);
