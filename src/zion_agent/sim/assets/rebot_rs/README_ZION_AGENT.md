# Vendored ReBot Arm B601-RS description (Zion Agent modifications)

Source: https://github.com/Seeed-Projects/reBot-DevArm — `Rebot_Arm_description/RS/`
(commit at time of vendoring: see repository history; CERN-OHL-W-2.0, licence text in
`LICENSE.reBot-DevArm`; camera asset attributions in `mjcf/THIRD_PARTY_MODELS.md` and
`mjcf/licenses/`).

Everything in this folder is an unmodified copy of the upstream RS description **except**:

* `mjcf/rs_arm_light.xml` — derived from `mjcf/rs_arm.xml` by removing the visual meshes,
  materials and geoms of the *inactive* wrist-camera variants (RealSense D435i, Gemini 2,
  UVC32; 107 one-line elements).  The arm itself, the collision meshes, the actuators, the
  `wrist_rgb` camera and all physics parameters are identical.  Rationale: on the 8 GB
  target the inactive camera variants alone cost ~300 MiB of RSS when MuJoCo compiles the
  model (881k -> 646k mesh vertices).  The harness scene XMLs include `rs_arm_light.xml`;
  `rs_arm.xml` is kept untouched for reference.

Measured on the development machine (i5-1235U, 8 GB RAM, MuJoCo 4.2.0):
`rs_arm.xml` scene load RSS ~1380 MiB, `rs_arm_light.xml` ~1081 MiB.
