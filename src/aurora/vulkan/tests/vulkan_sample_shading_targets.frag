#version 450
#ifdef STENCIL
#extension GL_ARB_shader_stencil_export : require
#endif
#ifdef INTERLOCK
#extension GL_ARB_fragment_shader_interlock : require
layout(sample_interlock_ordered) in;
#endif
/* Up to eight targets with a colour of their own for every sample. Only target
 * 3 reads the second varying and the texture. */
layout(constant_id = 0) const int TARGETS = 8;
layout(constant_id = 1) const bool KILL = false;
layout(constant_id = 2) const bool SAMPLED = false;
layout(constant_id = 3) const bool CHAIN = false;
layout(constant_id = 4) const int LAST_COMPS = 4;
layout(constant_id = 5) const bool WRITES = false;
layout(constant_id = 6) const bool LOOP = false;
layout(constant_id = 7) const bool BARRIER = false;
layout(constant_id = 8) const bool COORDS = false;
layout(constant_id = 9) const bool KILL_SAMPLE = false;
#ifdef INTERLOCK
/* Without the count, the critical section has no control flow. The loop runs for
 * the first sample only, ahead of the interlocks of all samples. */
layout(constant_id = 10) const bool COUNT = true;
#define LOOPS (LOOP && gl_SampleID == 0)
#else
#define LOOPS LOOP
#endif
#ifdef EARLY
layout(early_fragment_tests) in;
#endif
layout(push_constant) uniform Push { vec4 scale; } push;
layout(set = 0, binding = 0) uniform sampler2D image;
layout(set = 0, binding = 1) buffer Seen { uint seen[]; };
layout(location = 0) in vec4 a;
layout(location = 1) in vec2 b;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;

/* Write target N, or only the first LAST_COMPS components of the last one. */
#define OUT(n, value)                                                          \
   if (TARGETS > n) {                                                          \
      if (TARGETS > n + 1 || LAST_COMPS == 4)                                  \
         o##n = value;                                                         \
      else if (LAST_COMPS == 3)                                                \
         o##n.xyz = (value).xyz;                                               \
      else if (LAST_COMPS == 2)                                                \
         o##n.xy = (value).xy;                                                 \
      else                                                                     \
         o##n.x = (value).x;                                                   \
   }

/* Colours that share most of their components. */
#define COMMON(n)                                                              \
   if (TARGETS > n)                                                            \
      o##n = vec4(float(gl_SampleID), vec2(px), float(n));
#define TWO(n)                                                                 \
   if (TARGETS > n)                                                            \
      o##n.xy = vec2(float(gl_SampleID + 8 * n + 128 * px.x + 8192 * px.y),    \
                     float(px.y) + 0.25 * float(gl_SampleID));

/* Not worth computing twice, so it stays in registers or is spilled. */
vec4 next(vec4 x)
{
   for (int i = 0; i < 4; i++)
      x = fract(sin(x.yzwx * 12.9898 + x) * 43758.5453 + push.scale);
   return x;
}

void main()
{
   vec4 v = a * push.scale + float(gl_SampleID);
   int slot = 2 * (4 * int(gl_FragCoord.x) + gl_SampleID);
   if (LOOPS) {
      for (int i = 0; i < int(a.x * 8.0); i++)
         v = fract(v * 1.5 + 0.1);
   }
   if (WRITES)
      seen[slot] = 1;
   if (KILL && (int(gl_FragCoord.x) + gl_SampleID) % 3 == 0)
      discard;
   /* Known once the samples have a copy each: one copy is dead. */
   if (KILL_SAMPLE && gl_SampleID == 1)
      discard;
   if (WRITES)
      seen[slot + 1] = 1;
#ifdef INTERLOCK
   beginInvocationInterlockARB();
   if (COUNT)
      seen[slot]++;
   endInvocationInterlockARB();
#endif
   if (BARRIER)
      memoryBarrierBuffer();
   OUT(0, v)
   OUT(1, v.yzwx)
   OUT(2, v * v)
   OUT(3, SAMPLED ? texture(image, b) : v * b.xyxy)
   OUT(4, v + a)
   OUT(5, v - a)
   OUT(6, v.wzyx * a)
   OUT(7, v * a)
   if (CHAIN) {
      o0 = next(v);
      o1 = next(o0);
      o2 = next(o1);
      o3 = next(o2);
      o4 = next(o3);
      o5 = next(o4);
      if (TARGETS > 6)
         o6 = next(o5);
      if (TARGETS > 7)
         o7 = next(o6);
      /* Every colour also needs the last value. */
      vec4 last = next(TARGETS > 7 ? o7 : TARGETS > 6 ? o6 : o5);
      o0 += last;
      o1 += last;
      o2 += last;
      o3 += last;
      o4 += last;
      o5 += last;
      if (TARGETS > 6)
         o6 += last;
      if (TARGETS > 7)
         o7 += last;
   }
   if (COORDS) {
      ivec2 px = ivec2(gl_FragCoord.xy);
      COMMON(0)
      COMMON(1)
      COMMON(2)
      COMMON(3)
      COMMON(4)
      COMMON(5)
      TWO(6)
      TWO(7)
   }
#ifdef DEPTH
   gl_FragDepth = v.x * 0.125;
#endif
#ifdef STENCIL
   gl_FragStencilRefARB = int(v.y);
#endif
#ifdef MASK
   gl_SampleMask[0] = int(b.x * 16.0);
#endif
}
