#version 450
#ifdef LAYERED
#extension GL_ARB_shader_viewport_layer_array : require
#endif
/* A triangle over the whole target, with two varyings. */
layout(location = 0) out vec4 a;
layout(location = 1) out vec2 b;
#ifdef CULL
out gl_PerVertex {
   vec4 gl_Position;
   float gl_CullDistance[1];
};
#endif
void main()
{
   vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
   gl_Position = vec4(p * 2.0 - 1.0, 0.5, 1.0);
#ifdef CULL
   gl_CullDistance[0] = p.x + 1.0;
#endif
#ifdef LAYERED
   gl_Layer = gl_InstanceIndex;
#endif
   a = vec4(p, 1.0 - p);
   b = p.yx;
}
