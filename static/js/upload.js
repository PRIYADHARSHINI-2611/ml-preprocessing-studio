(function () {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  const form = document.getElementById("uploadForm");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("csvFileInput");
  const chooseFileBtn = document.getElementById("chooseFileBtn");
  const selectedFileBar = document.getElementById("selectedFileBar");
  const selectedFileName = document.getElementById("selectedFileName");
  const selectedFileSize = document.getElementById("selectedFileSize");
  const targetColumnSelect = document.getElementById("targetColumnSelect");
  const clearFileBtn = document.getElementById("clearFileBtn");
  const submitBtn = document.getElementById("submitUploadBtn");
  const submitSpinner = document.getElementById("submitSpinner");
  const submitLabel = document.getElementById("submitLabel");
  const clientErrorBox = document.getElementById("clientErrorBox");
  const clientErrorText = document.getElementById("clientErrorText");

  // Converts byte length into readable B, KB, or MB text for user confirmation.
  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  // Displays a validation error banner when a file fails extension, size, or empty checks.
  function showClientError(msg) {
    clientErrorText.textContent = msg;
    clientErrorBox.classList.remove("d-none");
  }

  // Hides any previous validation error banner before inspecting a newly picked file.
  function hideClientError() {
    clientErrorText.textContent = "";
    clientErrorBox.classList.add("d-none");
  }

  // Validates extension (.csv), non-empty size, and 10 MB upper bound in the browser.
  function validateFile(file) {
    if (!file) return "Please select a CSV file.";
    if (!file.name.toLowerCase().endsWith(".csv")) {
      return "Invalid file type. Only .csv files are allowed.";
    }
    if (file.size === 0) {
      return "The selected CSV file is empty (0 bytes).";
    }
    if (file.size > MAX_BYTES) {
      return "File exceeds the 10 MB upload limit (" + formatBytes(file.size) + ").";
    }
    return "";
  }

  // Parses a single CSV header line respecting RFC-4180 quoted commas.
  function parseCsvHeaderLine(line) {
    const headers = [];
    let current = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === "," && !inQuotes) {
        headers.push(current.trim());
        current = "";
      } else {
        current += ch;
      }
    }
    if (current.length > 0) headers.push(current.trim());
    return headers.filter(Boolean);
  }

  // Reads only the first chunk of the CSV in-browser to extract header names for
  // the optional Target Column dropdown before the file is uploaded.
  function populateHeaderOptions(file) {
    if (!targetColumnSelect) return;
    targetColumnSelect.innerHTML = '<option value="">None (unsupervised / exploratory)</option>';
    const slice = file.slice(0, 65536);
    const reader = new FileReader();
    reader.onload = function (evt) {
      const text = String(evt.target.result || "");
      const firstLine = text.split(/\r?\n/)[0] || "";
      if (!firstLine.trim()) return;
      const headers = parseCsvHeaderLine(firstLine);
      headers.forEach((h) => {
        const opt = document.createElement("option");
        opt.value = h;
        opt.textContent = h;
        targetColumnSelect.appendChild(opt);
      });
    };
    reader.readAsText(slice);
  }

  // Updates the staged file bar and enables form submission once validated.
  function handleSelectedFile(file) {
    hideClientError();
    const err = validateFile(file);
    if (err) {
      resetSelection();
      showClientError(err);
      return;
    }
    selectedFileName.textContent = file.name;
    selectedFileSize.textContent = formatBytes(file.size);
    selectedFileBar.classList.remove("d-none");
    submitBtn.disabled = false;
    populateHeaderOptions(file);
  }

  // Resets staged file input and UI controls back to initial empty state.
  function resetSelection() {
    fileInput.value = "";
    selectedFileBar.classList.add("d-none");
    submitBtn.disabled = true;
  }

  if (!form || !dropzone || !fileInput) return;

  dropzone.addEventListener("click", function (e) {
    if (e.target === chooseFileBtn) return;
    fileInput.click();
  });

  chooseFileBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    fileInput.click();
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files[0]) {
      handleSelectedFile(fileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", function (e) {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (!files || !files.length) return;
    const dt = new DataTransfer();
    dt.items.add(files[0]);
    fileInput.files = dt.files;
    handleSelectedFile(files[0]);
  });

  clearFileBtn.addEventListener("click", function () {
    hideClientError();
    resetSelection();
  });

  form.addEventListener("submit", function (e) {
    const file = fileInput.files && fileInput.files[0];
    const err = validateFile(file);
    if (err) {
      e.preventDefault();
      showClientError(err);
      return;
    }
    submitBtn.disabled = true;
    submitSpinner.classList.remove("d-none");
    submitLabel.textContent = "Profiling & Generating Recommendations...";
  });
})();
