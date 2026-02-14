<script lang="ts">
	let fileInput: HTMLInputElement;
	let status = $state<'idle' | 'uploading' | 'success' | 'error'>('idle');
	let errorMessage = $state('');

	async function handleUpload(e: Event) {
		e.preventDefault();
		if (!fileInput.files || fileInput.files.length === 0) return;

		status = 'uploading';
		const formData = new FormData();
		formData.append('image', fileInput.files[0]);

		try {
			const res = await fetch('/api/upload', {
				method: 'POST',
				body: formData
			});

			if (!res.ok) throw new Error('Upload failed');

			status = 'success';
			setTimeout(() => (status = 'idle'), 3000);
			fileInput.value = '';
		} catch (err) {
			status = 'error';
			errorMessage = 'Could not upload image.';
		}
	}
</script>

<div class="container">
	<h1>Upload Scene</h1>

	<form onsubmit={handleUpload}>
		<input type="file" accept="image/*" bind:this={fileInput} required />

		<button type="submit" disabled={status === 'uploading'}>
			{status === 'uploading' ? 'Uploading...' : 'Send to Server & Scene'}
		</button>
	</form>

	{#if status === 'success'}
		<p class="success">Image uploaded and forwarded!</p>
	{/if}

	{#if status === 'error'}
		<p class="error">{errorMessage}</p>
	{/if}
</div>

<style>
	.container {
		max-width: 400px;
		margin: 2rem auto;
		font-family: sans-serif;
	}
	form {
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}
	button {
		padding: 0.5rem;
		cursor: pointer;
	}
	.success {
		color: green;
	}
	.error {
		color: red;
	}
</style>
