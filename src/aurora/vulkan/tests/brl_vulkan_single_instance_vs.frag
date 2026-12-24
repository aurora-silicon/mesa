#version 450
/* The second round inverts the colour. */
layout(push_constant) uniform Round { float invert; };
layout(location = 0) in vec4 colour;
layout(location = 0) out vec4 result;

void main()
{
   result = abs(invert - colour);
}
