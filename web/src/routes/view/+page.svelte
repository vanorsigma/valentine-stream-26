<script lang="ts">
	let currentImageSrc = $state<string | null>(null);
	let lastTimestamp = $state<number>(0);
	let fileName = $state<string>('');

	async function checkForUpdates() {
		try {
			const res = await fetch('/api/upload');
			const data = await res.json();

			if (data.image && data.timestamp > lastTimestamp) {
				lastTimestamp = data.timestamp;
				fileName = data.filename;
				currentImageSrc = data.image;
			}
		} catch (err) {
			console.error('Polling error:', err);
		}
	}

	$effect(() => {
		checkForUpdates();
		const interval = setInterval(checkForUpdates, 1000);
		return () => clearInterval(interval);
	});
</script>

<div class="fullscreenframe">
	<img src={currentImageSrc} alt="Latest Scene" />
</div>

<style>
	.fullscreenframe {
		top: 0px;
		left: 0px;
		position: absolute;
		border: 0px;
		padding: 0px;
		margin: 0px;
		width: 100vw;
		height: 100vh;
	}

	img {
		min-width: 100%;
		height: auto;
		display: block;
	}
</style>
