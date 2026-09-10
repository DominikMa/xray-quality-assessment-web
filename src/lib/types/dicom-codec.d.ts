declare module '@cornerstonejs/dicom-codec' {
	type PixelData = Uint8Array | Int8Array | Uint16Array | Int16Array;

	interface ImageInfo {
		rows: number;
		columns: number;
		bitsAllocated: number;
		samplesPerPixel: number;
		signed: boolean;
		pixelRepresentation: number;
		[key: string]: unknown;
	}

	interface DecodeResult {
		imageFrame: PixelData;
		imageInfo: ImageInfo;
		processInfo: { duration: number };
	}

	interface DicomCodec {
		decode(
			imageFrame: Uint8Array,
			imageInfo: ImageInfo,
			transferSyntaxUID: string
		): Promise<DecodeResult>;
		getPixelData(imageFrame: PixelData, imageInfo: ImageInfo, transferSyntaxUID: string): PixelData;
		hasCodec(transferSyntaxUID: string): boolean;
	}

	const dicomCodec: DicomCodec;
	export default dicomCodec;
}
