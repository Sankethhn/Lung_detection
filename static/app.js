// static/js/app.js
// General helpers used by templates

function qs(selector) {
  return document.querySelector(selector);
}

function qsa(selector) {
  return document.querySelectorAll(selector);
}

// Simple snackbar flash (optional)
function showSnack(msg, type="info", timeout=3000) {
  const snack = document.createElement("div");
  snack.className = `snack ${type}`;
  snack.innerText = msg;
  document.body.appendChild(snack);
  setTimeout(()=> snack.classList.add("visible"), 50);
  setTimeout(()=> { snack.classList.remove("visible"); setTimeout(()=> snack.remove(),300); }, timeout);
}

// Add event listener for forms to show a "processing" state
document.addEventListener("DOMContentLoaded", function(){
  const forms = qsa("form");
  for (let f of forms){
    f.addEventListener("submit", function(){
      const btn = f.querySelector("button[type='submit']");
      if (btn) {
        btn.disabled = true;
        btn.dataset.orig = btn.innerText;
        btn.innerText = "Processing...";
      }
    });
  }
});
