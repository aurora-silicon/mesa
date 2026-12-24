#version 450
#extension GL_ARB_shader_draw_parameters : require
/* A quad per cell of a 4x5 grid. The matrix of the instance, found the way
 * D3D11 translators find SV_InstanceID, moves it one cell to the right for each
 * instance and gives it a depth that takes rounding. Its colour goes by the
 * index that includes the base instance. */
layout(set = 0, binding = 0, std140) uniform Instances {
   mat4 world[4];
   vec4 colours[8];
};
layout(location = 0) out vec4 colour;

void main()
{
   const uint id = uint(gl_InstanceIndex) - uint(gl_BaseInstanceARB);
   const uint cell = uint(gl_VertexIndex) / 4u;
   const vec2 corner = vec2(gl_VertexIndex & 1, (gl_VertexIndex >> 1) & 1);
   colour = colours[gl_InstanceIndex];
   gl_Position =
      world[id] * vec4(vec2(cell % 4u, cell / 4u) + corner, 0.3, 1.0);
}
