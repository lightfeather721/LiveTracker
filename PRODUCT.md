# Product

## Register

product

## Users

Android users who need to select and visually follow a physical object through a live rear-camera preview, primarily for short, focused tracking sessions.

## Product Purpose

Provide a fast, local-first workflow for starting a 1× camera preview, drawing one target region, keeping a rotation-aware overlay attached, and optionally asking a user-configured multimodal API about the selection.

## Brand Personality

Precise, focused, reassuring. The interface should feel like a dependable camera instrument rather than an experimental computer-vision demo.

## Anti-references

Avoid stale camera frames after stopping, decorative monitoring dashboards, opaque overlays that hide the target, and controls that compete with the preview.

## Design Principles

1. Keep the live image and target state visually dominant.
2. Make every camera state unmistakable before the user acts.
3. Use familiar Material behavior and concise status copy.
4. Keep tracking, initial recognition, and streaming speech-to-text local; upload only the final text and selection image after an explicit normal release.
5. Prefer immediate reselection and recovery over complex navigation.

## Motion tracking

- Fuse LK/RANSAC rotation with a downsampled OpenCV TrackerMIL appearance tracker.
- Periodically reseed features inside the current quad so animals and other deforming targets are not limited to selection-time keypoints.
- Use MIL as a short-term bridge when sparse optical flow temporarily loses enough points; declare loss only when both tracking signals fail.

## Settings

- Local Gemma recognition uses the GPU backend only; cloud-only mode bypasses local model preparation.
- Provide a dedicated MD3 settings screen with a live information-card preview.
- Let users adjust glass-card opacity from 30% to 100% in 5% steps and persist the result immediately.
- Let users configure an OpenAI-compatible endpoint, vision model, and Keystore-encrypted API key.

## Accessibility & Inclusion

Maintain Material contrast, never communicate tracking state by color alone, keep touch targets at least 48 dp, support system light/dark themes, and avoid decorative motion.

## Recognition overlay

- Resolve and persist the visually right edge only at selection time, then follow that same indexed edge through later 90° rotations. Use its outward normal to keep the card outside the quad. The MD3 plate is translucent glass without backdrop capture or blur.
- Freeze the exact selection-time preview frame, annotate the chosen object, and send that full frame to the local multimodal model; use the selected crop only for deterministic dominant-color analysis.
- Keep one GPU multimodal engine alive inside the dedicated `:recognition` process so native failures cannot terminate the camera and tracking UI.
- Keep preview start disabled until the GPU engine has actually completed model initialization.
- After local recognition, expose the existing press-and-hold button. Stream 16 kHz mono PCM from `AudioRecord` into an on-device Sherpa-ONNX bilingual Zipformer and show throttled partial text in the card. A normal release sends only final text plus the saved selection image; an 80 dp upward release, system pointer cancellation, or lifecycle stop discards the entire session and never calls AI. Replace the object-name line with the returned answer.
