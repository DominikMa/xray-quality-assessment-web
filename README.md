# X-Ray Quality Analyzer Web

A browser-based tool for assessing the quality of ankle, knee, and wrist radiographs. It reads DICOM files and runs the complete ONNX inference pipeline locally in the browser: body-part, view, and laterality recognition, ROI extraction, and quality assessment.

[Open the deployed application](https://dominikma.github.io/xray-quality-assessment-web/)

Patient images are never uploaded to a server. An internet connection is needed initially to load the application assets and ONNX Runtime.

<img width="950" height="765" alt="xray-quality-web" src="https://github.com/user-attachments/assets/c78a936f-e1c5-437c-a084-7524eeed6d27" />

## Supported input

- Single-frame CR and DX DICOM images
- `MONOCHROME1` and `MONOCHROME2` pixel data
- Native and common compressed transfer syntaxes, including JPEG Lossless, JPEG-LS, JPEG 2000, RLE Lossless, and HTJ2K

## Development

Install dependencies and start the development server:

```sh
npm install
npm run dev
```

Useful checks:

```sh
npm run check
npm run lint
npm run build
```

The production build is a static site written to `build/` and configured for deployment below `/xray-quality-assessment-web`.
