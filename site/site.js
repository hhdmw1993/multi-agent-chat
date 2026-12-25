'use strict';

const illustration = document.getElementById('illustration');
illustration.src = typeof RoundtableArt === 'undefined'
  ? './media/multi-chat-cover.jpg'
  : RoundtableArt.scene;
illustration.hidden = false;

const video = document.getElementById('video');
const play = document.getElementById('play');
const error = document.getElementById('play-error');
const chapters = document.querySelector('.chapters');
const buttons = [...chapters.querySelectorAll('button')];

function playDemo() {
  video.play().catch(() => {
    // Browsers may block autoplay. Keep the native controls and play button usable.
    play.hidden = video.currentTime > 0 || !error.hidden;
  });
}
function updateChapter() {
  const current = buttons.filter(button => Number(button.dataset.sec) <= video.currentTime).pop();
  for (const button of buttons) {
    if (button === current) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  }
}

video.addEventListener('timeupdate', updateChapter);
video.addEventListener('play', () => { play.hidden = true; });
video.addEventListener('ended', () => { play.hidden = false; });
function showPlaybackError() {
  error.hidden = false;
  play.hidden = true;
  chapters.hidden = true;
}
video.addEventListener('error', showPlaybackError);
video.querySelector('source').addEventListener('error', showPlaybackError);
play.hidden = false;
play.addEventListener('click', playDemo);
document.getElementById('watch').addEventListener('click', playDemo);
chapters.hidden = false;
for (const button of buttons) {
  button.addEventListener('click', () => {
    video.currentTime = Number(button.dataset.sec);
    playDemo();
    if (matchMedia('(max-width: 800px)').matches) {
      video.scrollIntoView({block: 'center'});
    }
  });
}

// A README link opens the demo directly. A normal homepage visit loads no video.
if (location.hash === '#demo' && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
  video.muted = true;
  playDemo();
}

const copy = document.getElementById('copy');
const commands = document.getElementById('commands');
const label = copy.querySelector('span');
let resetLabel;
copy.hidden = false;
copy.addEventListener('click', async () => {
  clearTimeout(resetLabel);
  try {
    await navigator.clipboard.writeText(commands.textContent);
    label.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(commands);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    label.textContent = 'Select and copy';
  }
  resetLabel = setTimeout(() => { label.textContent = 'Copy'; }, 3000);
});
