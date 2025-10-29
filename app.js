//Get references to all necessary HTML elements
const canvas = document.getElementById("drawing-canvas");
const context = canvas.getContext("2d"); //For drawing on the canvas, the pen
const clearBtn = document.getElementById("clear-button");
const predictBtn = document.getElementById("predict-button");
const resultDiv = document.getElementById("result");

//Set up drawing parameters/functionality
let isDrawing = false;
let lastX = 0;
let lastY = 0;

// Function to "clear" the canvas by drawing a white background
function initializeCanvas() {
  context.fillStyle = "#FFFFFF"; // White
  context.fillRect(0, 0, canvas.width, canvas.height); // Fill the whole canvas
}

//Detect mouse events for drawing, could even add touch events for mobile support
canvas.addEventListener("mousedown", (e) => {
  isDrawing = true;
  [lastX, lastY] = [e.offsetX, e.offsetY];
});
canvas.addEventListener("mousemove", draw);
canvas.addEventListener("mouseup", () => (isDrawing = false));
canvas.addEventListener("mouseout", () => (isDrawing = false));

//Drawing function
function draw(e) {
  if (!isDrawing) return;
  context.strokeStyle = "#000000"; //Default black to contrast white background
  context.lineWidth = 25; //Thickness of the pen
  context.lineCap = "round";

  context.beginPath();
  context.moveTo(lastX, lastY);
  context.lineTo(e.offsetX, e.offsetY);
  context.stroke();
  [lastX, lastY] = [e.offsetX, e.offsetY];
}
// Clear the canvas
clearBtn.addEventListener("click", () => {
  // Instead of clearRect, we re-draw the white background
  initializeCanvas();
  resultDiv.textContent = "";
});

//Clear the canvas
clearBtn.addEventListener("click", () => {
  initializeCanvas();
  context.beginPath();
  resultDiv.textContent = "";
});

//Predict the drawn digit
predictBtn.addEventListener("click", async () => {
  const dataURL = canvas.toDataURL("image/png");
  const response = await fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ image: dataURL }),
  });
  const result = await response.json();
  resultDiv.textContent = `Predicted Digit: ${result.prediction}`;
});

//Initialize the canvas on page load
initializeCanvas();
