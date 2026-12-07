# Security policy

## Scope

This is a local-only measurement tool. The workbench binds to `127.0.0.1`, checks
the `Host` and `Origin` headers, and refuses requests from other origins. It has
no authentication, no remote API and no outbound network calls beyond the
package managers you use yourself.

The realistic security concerns are therefore:

- captured images and depth frames, which contain identifiable people or
  customer parts;
- calibration and session files under `data/`, which carry camera serials;
- running the workbench on a shared machine where another local user can reach
  the port.

## Reporting

Do not open a public issue for a vulnerability. Send a private report through the
GitHub security advisory page of this repository, including the version, a
reproduction and the impact you believe it has.

## Handling data

- Captured frames are written under `calib_raw/` and `data/`, both ignored by
  Git. Do not commit them.
- Before sharing a session, delete or replace `data/` and `calib_raw/`.
- If you need to publish a recording, remove faces and serial numbers, or
  replace the content with a synthetic sample.
