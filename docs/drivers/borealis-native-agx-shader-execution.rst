Borealis native AGX shader execution
====================================

Native AGX shader execution runs Metal shaders that Apple's own Metal
compiler built, unchanged, on Borealis. Apple's compiler runs on the same Mac
as the Metal application and produces AGX machine code. Borealis checks that
code, imports it as a Vulkan shader and runs it on the GPU. Nothing is
translated and nothing falls back: a pipeline that Borealis cannot import is
refused, and the refusal names the pipeline and the reason.

The Metal applications come from two runtimes that run on Aurora Linux on
Apple silicon: the iOS simulator (iSim) and the macOS-on-Linux runtime. Both
send their Metal work to ``mtlvk``, a Metal-to-Vulkan service built on the
metal2vulkan runtime. Those projects live outside this tree.

This page covers the Borealis side (the ``hk_isim_*`` import path in
``src/aurora/vulkan``) and how to build, run and check the whole path.

Native mode and plain mode
--------------------------

``mtlvk`` is built in one of two ways, and each build does only one thing.

Plain mode
   ``mtlvk`` built without features. metal2vulkan translates each Metal
   library (AIR) to SPIR-V, and Borealis compiles the SPIR-V through NIR like
   any other Vulkan application. Apple's compiler is not involved.

Native mode
   ``mtlvk`` built with the ``native-agx`` cargo feature. For each pipeline,
   the runtime asks Apple's compiler on this Mac for AGX code, and Borealis
   imports that code. Translation is compiled out of this build.

You choose the mode by choosing the binary. There is no runtime switch inside
one binary and no fallback from one mode to the other:

* a native build refuses to start without ``ISIM_AGX_ICD``
  (``mtlvk: native AGX requires ISIM_AGX_ICD``);
* a plain build refuses to start when any ``ISIM_AGX_*`` variable is set
  (``mtlvk: native AGX requested from a build without --features native-agx``).

Plain mode is the reference. It runs the same scenes on the same Borealis
driver, and native mode must produce the same pixels.

How it works
------------

.. code-block:: text

   Metal application (an iOS app in iSim, or a macOS app under Darling)
     |  Metal API calls
     v
   iSim or macOS runtime: its Metal layer sends wire requests
   (library, function, render/compute/mesh pipeline, command buffer)
     |  Unix socket
     v
   mtlvk, built with --features native-agx (metal2vulkan runtime)
     |  compile request: pipeline descriptor, state, stage libraries
     v
   on-Mac compiler, oncc.py serve                  (same Mac)
     |  runs Apple's metallib and applegpu-nt for this GPU in a
     |  private Darling prefix; the recipe generator reads Apple's
     |  metadata and writes a recipe plus the stage linkage
     |  reply: an AGX1 record, bound to the request by SHA-256
     v
   mtlvk checks the reply against its request, then calls the
   import entry points of the Borealis library named by ISIM_AGX_ICD
     |
     v
   Borealis hk_isim_* import: checks chip, recipe, code digests and
   the stage interface; builds the uniform loaders, resource tables,
   tile layout and launch state; creates a VkShaderEXT
     |
     v
   AGX GPU, through the drm/aurora kernel driver

The pieces in this tree:

* ``hk_isim.h``: the recipe ABI shared with the compiler's recipe generator
  (load bindings, recipe flags, limits).
* ``hk_isim_render.h``, ``hk_isim_dynamic.h``, ``hk_isim_dynamic_link.h``,
  ``hk_isim_tiles.h``: render pipelines (vertex and fragment), their stage
  linkage and the fragment tile accesses.
* ``hk_isim_compute.h``, ``hk_isim_compute_abi.h``,
  ``hk_isim_compute_ranges.h``: compute kernels, including ray-query kernels.
* ``hk_isim_mesh.h``, ``hk_isim_mesh_link.h``, ``hk_isim_tess.h``: mesh,
  object and post-tessellation pipelines.
* ``hk_isim_heap.h``, ``hk_isim_heaps.h``, ``hk_isim_image.h``: Metal
  argument buffers, resource heaps and texture descriptors in the form
  Apple-compiled code reads.
* ``hk_isim_ranges.h``, ``hk_isim_stream.h``, ``hk_isim_draw.h``: uniform
  range replay and the batched draw stream.

The runtime loads the Borealis library named by ``ISIM_AGX_ICD`` and calls
its exported ``isim_*`` entry points (for example ``isim_import_dynamic``,
``isim_create_compute``, ``isim_import_mesh``, ``isim_cmd_stream`` and
``isim_recipe_accept``). ``isim_recipe_accept`` reports which recipe
features this driver accepts, so the recipe generator never emits a recipe
the driver would refuse.

Supported GPUs
--------------

======  =================  ========
Chip    Machines           ISA
======  =================  ========
G15S    M3 Pro             AGX3B
G16G    M4                 AGX3B
G17P    A18 Pro (Neo)      AGX3B
G17S    M5 Pro             AGX3C
======  =================  ========

Each compiler reply names its target chip, and one Borealis build imports
replies for any of these chips. Other chips have no native path; use plain
mode there.

What you need
-------------

On the Mac that runs the application:

* Aurora Linux with the drm/aurora kernel driver.
* Borealis built from this branch (see below).
* ``mtlvk`` built with ``--features native-agx``, and ``mtlvk`` built without
  features for plain runs.
* iSim's rootless Darling install (``dinst/opt``), which the compiler and the
  macOS runtime use.
* Apple's Metal toolchain, installed on this Mac by you (see
  :ref:`native-agx-compiler`).
* For the compiler's recipe generator: Python 3, ``libblake3`` (the
  ``libblake3`` package, or any build of the BLAKE3 C library on
  ``LD_LIBRARY_PATH``), the generator scripts from iSim's
  ``tests/metal/native`` and this tree's ``src/aurora/compiler/agx3_compose``.

Build Borealis
--------------

The render import includes ``src/aurora/vulkan/hk_isim_generated.h``, a per-chip
table of optional static rows. The table is generated from compiler output, so
it is never committed. The on-Mac compiler path needs no static rows. Before
the first build, create the header with an empty table:

.. code-block:: c

   /* No static rows: every native program comes from the on-Mac compiler. */
   #define ISIM_CHIP AGX_CHIP_G15S
   static const struct isim_recipe recipes[] = {};
   static void isim_linkage(struct hk_shader *s, unsigned id, bool fs)
   {
      UNREACHABLE("no generated graphics programs");
   }

``ISIM_CHIP`` only names the chip of the static rows; with an empty table it
has no effect. A build without this header stops with
``hk_isim_generated.h: No such file or directory``. Do not commit the header.

Then build the Aurora Vulkan driver as usual. On the Mac itself:

.. code-block:: sh

   meson setup build -Dvulkan-drivers=aurora -Dgallium-drivers= \
       -Dplatforms=x11,wayland -Dmesa-clc=enabled -Dprecomp-compiler=enabled \
       -Dbuild-tests=true
   ninja -C build
   meson test -C build hk_isim_ranges hk_isim_stream

For an AArch64 cross build, build ``mesa_clc`` and ``asahi_clc`` for the
build machine first and use ``-Dmesa-clc=system -Dprecomp-compiler=system``
with your cross file.

``hk_isim_ranges`` and ``hk_isim_stream`` are host tests of the uniform range
replay and the draw stream. Do not install this driver system-wide. Point a
Vulkan loader overlay at the built library instead:

.. code-block:: sh

   echo '{"file_format_version":"1.0.0","ICD":{"library_path":"/abs/path/libvulkan_aurora.so","api_version":"1.4.0"}}' > overlay.json

Use an absolute ``library_path``.

Build mtlvk
-----------

In the iSim checkout, in ``linux/mtlvk`` (for AArch64):

.. code-block:: sh

   cargo build --locked --release --features native-agx --bin mtlvk   # native
   cargo build --locked --release --bin mtlvk                         # plain

Keep the two binaries apart, for example as ``mtlvk`` and ``mtlvk-plain``.

What a test kit contains
~~~~~~~~~~~~~~~~~~~~~~~~

The kits used for hardware runs hold exactly what a run needs and nothing
from Apple:

* ``mtlvk`` (native) and ``mtlvk-plain``;
* ``libvulkan_aurora-<chip>.so`` and ``overlay-<chip>.json``;
* the on-Mac compiler's generator: iSim's ``tests/metal/native`` scripts,
  this tree's ``src/aurora/compiler/agx3_compose`` and ``libblake3``;
* ``darling-holder.sh``, the runner script and a ``SHA256SUMS`` manifest.

Apple's toolchain is never in a kit. Each Mac uses its own install.

.. _native-agx-compiler:

Install Apple's compiler on the Mac
-----------------------------------

Install the toolchain on the Mac that runs the application, with iSim's
launcher:

.. code-block:: sh

   x86sim dev setup metal --native

This downloads Apple's Metal toolchain asset directly from Apple to this Mac
and installs it under ``$XDG_DATA_HOME/omarchy-apple-dev/metal/``. On an
AArch64 host it keeps the arm64 slice, which runs under iSim's Darling on the
Mac. ``--native`` adds Apple's AGX back end (``applegpu-nt``) to the install.
Use the resulting ``metal-<build>`` directory as the compiler's toolchain.

Run
---

Start the on-Mac compiler
~~~~~~~~~~~~~~~~~~~~~~~~~

The compiler is a server on a Unix socket. It keeps Apple's tools warm in its
own Darling holder and prefix, so a compile does not wait for a process or
container start, and it keeps a private reply cache on this Mac.

.. code-block:: sh

   chip=g16g        # g15s (M3 Pro), g16g (M4), g17p (A18 Pro), g17s (M5 Pro)
   src=$ISIM/tests/metal/native
   export ISIM_DARLING_TREE=/path/to/dinst/opt
   export ISIM_RUN=$PRIVATE/run DPREFIX=$PRIVATE/dprefix
   python3 -B "$src/oncc.py" serve "$PRIVATE/oncc.sock" --chip "$chip" \
       --toolchain "$TOOLCHAIN" --mesa "$MESA" \
       --darling "$ISIM/tools/native/darling-holder.sh" \
       --cache "$PRIVATE/cache" --jobs 4

``$TOOLCHAIN`` is the ``metal-<build>`` directory from the install step,
``$MESA`` is a tree with ``src/aurora/compiler/agx3_compose`` and
``$PRIVATE`` is a directory only you can read (``mkdir -m 700``). Wait for
the line ``oncc: ready on ...``. With ``--rest N`` the server stops its Darling
holder and tools after ``N`` idle seconds and starts them again on the next
compile. Stop it with ``SIGTERM``, then run ``darling-holder.sh shutdown``
with the same ``DPREFIX`` and stop the holder process named in
``$ISIM_RUN/userns.pid``.

Start mtlvk
~~~~~~~~~~~

Native:

.. code-block:: sh

   export VK_DRIVER_FILES=$PWD/overlay.json VK_LOADER_LAYERS_DISABLE='~all~'
   export MESA_SHADER_CACHE_DISABLE=true MTLVK_CACHE_ROOT=$PRIVATE/mtlvk-cache
   export ISIM_AGX_ICD=/abs/path/libvulkan_aurora.so
   export ISIM_AGX_SOCKET=$PRIVATE/oncc.sock ISIM_AGX_COMPILER=$src/oncc.py
   ./mtlvk "$MTLVK_SOCKET"

Plain: unset every ``ISIM_AGX_*`` variable, keep ``VK_DRIVER_FILES`` and run
``./mtlvk-plain "$MTLVK_SOCKET"``.

======================= ==================================================
Variable                Meaning
======================= ==================================================
``ISIM_AGX_ICD``        Absolute path of the Borealis library that imports
                        the AGX code. Required in native mode.
``ISIM_AGX_SOCKET``     Absolute path of the on-Mac compiler's socket.
                        mtlvk connects to it directly.
``ISIM_AGX_COMPILER``   Absolute path of ``oncc.py``, run as a client only
                        when the socket cannot be reached directly.
``ISIM_AGX_CACHE``      Optional read-only directory of compiler replies.
                        Leave it unset; the on-Mac compiler keeps its own
                        cache.
``VK_DRIVER_FILES``     The overlay JSON that points at the same Borealis
                        library.
======================= ==================================================

A native mtlvk prints ``mtlvk: native AGX only, translation disabled`` at
start.

Point the application at mtlvk
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* iSim: ``tools/native/build.sh boot`` starts the mtlvk named by
  ``ISIM_MTLVK_BIN``. Set it to the native or the plain binary, with the
  environment above.
* macOS-on-Linux: the program runs under Darling with
  ``X86SIM_MTLVK_SOCKET`` set to mtlvk's socket and ``DYLD_FRAMEWORK_PATH``
  set to the runtime's Metal framework.

Check that it works
-------------------

In native mode, every imported pipeline prints a line:

* ``mtlvk: direct AGX <vertex>/<fragment>`` for a render pipeline;
* ``mtlvk: direct AGX kernel <name>`` for a compute kernel;
* ``mtlvk: direct AGX mesh <mesh>/<fragment> ...`` for a mesh pipeline.

A run is good only if it has no ``NATIVE REFUSAL`` line, the pixels match
plain mode, and the kernel log shows no new GPU fault, GPU recovery or GPU job
failure.

The 3D Metal suite
~~~~~~~~~~~~~~~~~~

iSim's ``tests/metal/native/suite`` holds small Metal scenes with the exact
pixels Metal must produce. In a suite kit, start the on-Mac compiler with its
socket at ``compiler.sock`` in the kit directory, then run:

.. code-block:: sh

   ./run.sh <chip>          # native
   ./run.sh plain-<chip>    # plain, same Borealis driver

A case passes only if every check matches, mtlvk translated nothing and every
render pipeline was imported direct to AGX. Each case runs in its own
process, so one refusal ends only that case. Results are in
``out-<mode>/results.tsv``.

A macOS Metal program
~~~~~~~~~~~~~~~~~~~~~

The macOS-on-Linux kit runs a small macOS arm64 Metal program under Darling,
first natively (cold, then warm) and then in plain mode:

.. code-block:: sh

   MM_ONCC=<on-Mac compiler install> ./run.sh <chip> [native,native,plain] [tests]

``MM_ONCC`` is a directory whose ``toolchain/`` is the install from
:ref:`native-agx-compiler`. Without it, native mode stops with
``<chip> on-Mac compiler missing => FAIL``. The runner prints one verdict per
mode and test, the compiler's cached and compiled counts, the GPU fault,
recovery and job-failure deltas, and a final ``=> PASS`` or ``=> FAIL``.

What is refused
---------------

Native mode imports a pipeline only when every part of it is understood.
Everything else is refused by name. The list below is what this branch
refuses today.

* **Tile render pipelines** (``dispatchThreadsPerTile``) and imageblocks in
  fragment functions. Borealis has only background and end-of-tile programs,
  and allocates no tile memory for imageblock data.
* **Mesh object stage on G15S, G16G and G17P.** These GPUs run task stages
  in software, which an Apple object program cannot join. Object functions
  are imported on G17S only.
* **Mesh grids on G15S, G16G and G17P.** An imported mesh program reads its
  threadgroup position from the hardware workgroup ID, so it is exact only
  when its draw is one launch of the API grid. This branch accepts a direct
  grid of at most 2^19 - 1 workgroups with ``y`` at most 65,535, and refuses
  indirect mesh draws. The hardware runs no launch of 2^20 or more
  workgroups, so a single-launch import can never exceed 2^20 - 1. G17S
  takes any grid within the device limits, direct or indirect.
* **Tensors** (``MTLTensor``). Plain mode has no translation for tensor
  arguments and refuses them by name. Native import of kernels with tensor
  arguments is not in this branch, so native mode refuses them too.
* **Ray queries.** On G15S every Apple-compiled ray-query kernel is refused
  until it has its own hardware evidence. On G16G and G17P only the
  primitive, instance and query payload profiles are admitted; a kernel
  that uses the compact ray-query layout needs the device's compact
  ray-query state and is refused without it. On G17S the kernel needs the
  M5 ray-tracing table. Linked intersection functions on G15S, G16G and
  G17P, and ``intersection_query`` candidates on G17S, are refused by the
  compiler's recipe generator.

Debugging
---------

mtlvk log
~~~~~~~~~

Every refusal starts with ``NATIVE REFUSAL``, so a run's refusals can be
counted with ``grep -c 'NATIVE REFUSAL'``:

* ``NATIVE REFUSAL: native AGX required, RPS_NEW <id> <name> failed: <reason>``
  (render), ``CPS_NEW`` (compute), ``MESH_RPS_NEW`` (mesh) and
  ``TILE_RPS_NEW`` (tile pipelines);
* ``NATIVE REFUSAL: native AGX draw refused: <reason>`` and
  ``NATIVE REFUSAL: native AGX requires every draw, skipping <name>``;
* ``NATIVE REFUSAL: native command buffer <id> failed on GPU``.

Borealis log
~~~~~~~~~~~~

Borealis logs why it refused an import or a launch. The lines start with
``isim:``, for example:

* ``isim: compute recipe refused: it does not decode, or asks for ...``;
* ``isim: compute code refused: its digest is not its recipe's``;
* ``isim: kernel refused: threadgroup size ... past the device's ...``;
* ``isim: recipe <n>: an access runs past attachment <n>'s <n>-byte slot``;
* ``isim: ray-tracing kernel refused ...`` with the missing piece named;
* ``isim: imageblock kernel refused on <chip>: ...``;
* ``isim: stream op <op> (<n>) at word <n> of <n> refused: <reason>``.

``strings libvulkan_aurora.so | grep isim-chip`` prints the chip of the
library's static rows. With the empty table it has no effect on imports.

Compiler log
~~~~~~~~~~~~

The on-Mac compiler prints ``oncc: ready on <socket>`` once it is up, one
line per request (``oncc: <digest> <state> <seconds> s``, where the state is
``compiled``, ``cached``, ``joined`` or ``ahead``) and a final ``oncc: stats``
line. The recipe generator refuses with
``unsupported ...`` and the reason, for example
``unsupported fragment binding slot <n>``. mtlvk then logs the refusal as a
``NATIVE REFUSAL`` line.

GPU fault, recovery and job-failure gates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Count these kernel log lines before and after a run. All three deltas must
be 0:

* faults: ``gpu fault``, ``agx.*fault``, ``firmware (crash|panic)``,
  ``channel .* timed out``;
* recoveries: ``gpu recovery``, ``fw event tag=``;
* job failures: ``GPU work of a client failed``, ``refused a submission``.

A run with wrong pixels, a refusal or a non-zero delta has failed, even when
its exit status is 0.

Legal and data rules
--------------------

* Apple's compiler and frameworks are used in place, on the user's own Mac.
  The user installs them from Apple. Aurora Silicon never redistributes
  them, and no kit, package or repository of ours contains them.
* Compiler output is made on the Mac that runs the application and stays
  there. Do not ship compiled programs or reply caches made on another
  machine.
* Use only unencrypted applications. Nothing here circumvents FairPlay or any
  other DRM, and nothing here will.
* This tree contains no Apple code, no instruction listings and no tables
  copied from Apple software. Borealis describes the interfaces it imports
  with its own named fields, from Apple's compiler metadata and from
  measurements on hardware. Generated tables such as
  ``hk_isim_generated.h`` are never committed.
