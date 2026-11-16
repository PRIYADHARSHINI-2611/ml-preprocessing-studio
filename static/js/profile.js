(function () {
  "use strict";

  const searchInput = document.getElementById("columnSearchInput");
  const filterButtons = document.querySelectorAll("[data-column-filter]");
  const columnRows = document.querySelectorAll("[data-column-row]");
  const emptyFilterState = document.getElementById("emptyFilterState");
  const visibleCountLabel = document.getElementById("visibleColumnCount");

  let activeFilter = "all";
  let searchQuery = "";

  // Filters the column profile table rows in real time by category tab
  // (all, warnings, numeric, categorical) and column name search query.
  function applyColumnFilters() {
    let visibleCount = 0;

    columnRows.forEach(function (row) {
      const colName = (row.getAttribute("data-col-name") || "").toLowerCase();
      const colType = row.getAttribute("data-col-type") || "";
      const hasWarning = row.getAttribute("data-has-warning") === "true";

      const matchesSearch = colName.includes(searchQuery);
      let matchesFilter = true;

      if (activeFilter === "warning") {
        matchesFilter = hasWarning;
      } else if (activeFilter === "numeric") {
        matchesFilter = colType === "numeric";
      } else if (activeFilter === "categorical") {
        matchesFilter = colType === "categorical";
      }

      const shouldShow = matchesSearch && matchesFilter;
      row.classList.toggle("d-none", !shouldShow);
      if (shouldShow) {
        visibleCount += 1;
      }
    });

    if (visibleCountLabel) {
      visibleCountLabel.textContent = visibleCount + " shown";
    }
    if (emptyFilterState) {
      emptyFilterState.classList.toggle("d-none", visibleCount > 0);
    }
  }

  if (!columnRows.length) {
    return;
  }

  filterButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      filterButtons.forEach(function (b) {
        b.classList.remove("active");
      });
      btn.classList.add("active");
      activeFilter = btn.getAttribute("data-column-filter") || "all";
      applyColumnFilters();
    });
  });

  if (searchInput) {
    searchInput.addEventListener("input", function () {
      searchQuery = searchInput.value.trim().toLowerCase();
      applyColumnFilters();
    });
  }
})();
