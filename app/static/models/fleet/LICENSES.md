# Vehicle models: sources and licences

Every file here is CC0 1.0 Universal (public domain dedication, https://creativecommons.org/publicdomain/zero/1.0/).
Checked on 2026-12-19 on the download page and in the licence file inside the Kenney download. Packed by
`src/inertis/display/pack_fleet.py`: triangles are split by part (paint, glass, tyre, rim, trim, plate, lights) with one named
material each; the geometry is not changed. These are representative class models, not the actual make or model.

| file | drawn for | source model | author | page | licence |
|---|---|---|---|---|---|
| hatchback.glb | car | Car Kit 3.1: hatchback-sports.glb | Kenney (www.kenney.nl) | https://opengameart.org/content/car-kit | CC0 1.0 |
| sedan.glb | car | Car Kit 3.1: sedan.glb | Kenney | same | CC0 1.0 |
| suv.glb | car | Car Kit 3.1: suv.glb | Kenney | same | CC0 1.0 |
| estate.glb | car | Car Kit 3.1: suv-luxury.glb | Kenney | same | CC0 1.0 |
| van.glb | van | Car Kit 3.1: van.glb | Kenney | same | CC0 1.0 |
| pickup.glb | truck (short) | Car Kit 3.1: truck.glb | Kenney | same | CC0 1.0 |
| truck.glb | truck | Car Kit 3.1: delivery.glb | Kenney | same | CC0 1.0 |
| bus.glb | bus | 3D Bus (BUS.obj) | ajanhallinta | https://opengameart.org/content/3d-bus | CC0 1.0 |

Download: kenney_car-kit_3.1.zip, sha256 fac7dacac5c7874348cf19729af3ef205f3d366493edaf0a827d93f4fdf3d0c4. The bus is the file
already packed (`app/static/models/vehicles/bus.glb`). It is the one body by another author: the Kenney kit has no bus.

## Looked at and not used
- **Quaternius "LowPoly Cars"** (CC0, https://opengameart.org/content/lowpoly-cars, sha256
  40b1f046227d1d7d3bc208e6dffb36803af71fa62476e371019d76860f08ce07): six cars only, no van, truck or bus; wheels are merged into
  one object, so they cannot roll or steer; there is no separate glass or light material. Mixing it in would make the fleet
  less consistent.
