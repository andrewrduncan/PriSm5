# Ray tracing

PS5 programs walk the tree of boxes and triangles themselves and use one instruction,
`image_bvh_intersect_ray` (or its form with 64-bit node pointers), to test a ray against a node.
PriSm5 translates it in one of two ways (`crates/rdna/src/translate/bvh.rs`):

- **Arithmetic**, on every card: a function that does the test as the hardware documents it.
- **The card's own instruction**, where the driver offers `VK_MESAX_shader_bvh_intersect_ray`:
  AMD cards under RADV with the patch in [`drivers/radv-bvh`](../drivers/radv-bvh/README.md).
  `DS_RT_HW=0` turns it off; `tune rt_hw 0` and `1` switch it while the game runs.

The log says which one runs (`ray tests: ...`).

With the arithmetic, a walk reads its nodes and its stack with fewer look-ups in the guest page
table. `DS_RAY_WALK=0` (or `tune ray_walk 0`) turns that off.

## The card's instruction on the title's memory

A node's address goes through the guest page table, like any address a program computes. The
descriptor PriSm5 passes spans all memory, and the node pointer carries the whole device address.
From the title's descriptor come the box growth, the sorting and the triangle return mode. The bits
that later generations gave a meaning stay zero, as RDNA 2 asks for.

- A node the title does not map answers as a miss, and is mapped from then on.
- A box node with 32-bit bounds can lie across two 4 KiB pages. Where those are apart for the GPU,
  the arithmetic does that test.
- A hit past the ray's extent is made a miss, and with return mode 0 the id is made that triangle's
  byte. The card leaves both to the program; the arithmetic does not.

## How the two differ

`prism5 --app GAME --bvh-check N` runs N rounds of random rays and nodes through the interpreter,
the arithmetic and the card, for both forms, 16-bit directions and three descriptors. It checks
every difference against the same test in 64 bits and names the reason (`rdna::conformance::rays::Why`).
On a Radeon 8060S (RDNA 3.5) and, with the same counts for the card, on an RX 9070 XT (RDNA 4), of 9.8 million rays:

| Reason | Meaning |
|---|---|
| (equal) | 65 to 76 % of the rays, bit for bit |
| Rounding | the same hit, other last bits in the four words |
| MissWords | both miss; the weights of a miss differ |
| Edge, Origin, Grazing, Extent | within rounding of an edge, the ray's origin, the triangle's plane or the extent, each hits by its own rule |
| Nan | a NaN in the ray or the triangle |
| NanBox | a box whose minimum is NaN and whose maximum is not: the card may enter it |
| BoxRounding | a box within rounding of the ray, or boxes at the same distance in another order |
| Unexplained | none; one would fail the check |

The rays aim at edges, corners and special values on purpose, so a game sees far fewer of these.

## Speed

On the Radeon 8060S, the card's instruction against the arithmetic: Galactic Racer, parked and switched
while it ran, 29.6 against 28.5 fps (+3.9 %). Wolverine: 8.7 against 8.3, too noisy to be sure. The node
tests are a small part of these frames; building the trees and shading what the rays hit are not
touched. A game that traces more should gain more.

On the RX 9070 XT (RDNA 4), GTA 6's prison window, standing still, switched while it ran: 1.76 against
1.54 frames a second (+14 %), 476 against 565 ms of GPU time a frame. Nine tenths of that are the five or
six programs that trace, with the card's test too: what remains is their walk through the tree.
