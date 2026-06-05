const sentimentDisplay = document.getElementById("sentiment");
const confidenceDisplay = document.getElementById("confidence");
const recordBtn = document.getElementById("recordBtn");
const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const playerSection = document.getElementById("playerSection");
const audioPlayer = document.getElementById("audioPlayer");

recordBtn.addEventListener("click", async () => {
  sentimentDisplay.innerText = "🎙️ Listening...";
  const response = await fetch("/predict");
  const data = await response.json();
  updateUI(data);
});

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    alert("Please choose a file first!");
    return;
  }

  const formData = new FormData();
  formData.append("audio", file);

  sentimentDisplay.innerText = "⏳ Processing file...";
  const response = await fetch("/upload", {
    method: "POST",
    body: formData,
  });

  const data = await response.json();
  updateUI(data);
});

function updateUI(data) {
  sentimentDisplay.innerText = `Sentiment: ${data.sentiment.toUpperCase()}`;
  confidenceDisplay.innerText = `Confidence: ${data.confidence}%`;

  if (data.audio_url) {
    playerSection.style.display = "block";
    audioPlayer.src = data.audio_url;
    audioPlayer.load();
  }

  if (data.sentiment === "hate") {
    document.body.style.background = "#b91c1c";
  } else if (data.sentiment === "offensive") {
    document.body.style.background = "#ca8a04";
  } else {
    document.body.style.background = "#15803d";
  }
}
