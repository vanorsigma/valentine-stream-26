import { json, type RequestHandler } from '@sveltejs/kit';
import { Buffer } from 'node:buffer';

interface StoredImage {
	base64: string;
	mimeType: string;
	filename: string;
	timestamp: number;
}

let latestFile: StoredImage | null = null;

export const POST: RequestHandler = async ({ request }) => {
	try {
		const formData = await request.formData();
		const file = formData.get('image') as File;

		if (!file || file.size === 0) {
			return json({ error: 'No file uploaded' }, { status: 400 });
		}

		const arrayBuffer = await file.arrayBuffer();
        const buffer = Buffer.from(arrayBuffer);
        const base64 = buffer.toString('base64');

		latestFile = {
			base64,
			mimeType: file.type || 'application/octet-stream',
			filename: file.name,
			timestamp: Date.now()
		};

		const externalFormData = new FormData();
		externalFormData.append('file', file);
		const externalResponse = await fetch('http://localhost:5123/scene', {
			method: 'POST',
			body: externalFormData
		});

		if (!externalResponse.ok) {
			console.warn('External file forwarding failed.');
		}

		return json({ success: true });
	} catch (err) {
		console.error(err);
		return json({ error: 'Internal Server Error' }, { status: 500 });
	}
};

export const GET: RequestHandler = async ({ request }) => {
	if (!latestFile) {
		return json({ image: null });
	}

	const dataURI = `data:${latestFile.mimeType};base64,${latestFile.base64}`;
	return json({
		image: dataURI,
		filename: latestFile.filename,
		timestamp: Date.now()
	});
};
