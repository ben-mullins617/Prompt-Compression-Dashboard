const actionButton = document.querySelector("#action-button");
const status = document.querySelector("#status");

actionButton.addEventListener("click", () => {
  status.textContent = "JavaScript is working.";
});
