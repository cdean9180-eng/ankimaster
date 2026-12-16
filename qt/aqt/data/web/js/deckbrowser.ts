/* Copyright: Anki Software, LLC and contributors
 * License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html */

$(init);

function init() {
    setupGlobalSearch();
    $("tr.deck").draggable({
        scroll: false,

        // can't use "helper: 'clone'" because of a bug in jQuery 1.5
        helper: function(_event) {
            return $(this).clone(false);
        },
        delay: 200,
        opacity: 0.7,
    });
    $("tr.deck").droppable({
        drop: handleDropEvent,
        hoverClass: "drag-hover",
    });
    $("tr.top-level-drag-row").droppable({
        drop: handleDropEvent,
        hoverClass: "drag-hover",
    });
}

function handleDropEvent(event, ui) {
    const draggedDeckId = ui.draggable.attr("id");
    const ontoDeckId = $(this).attr("id") || "";

    pycmd("drag:" + draggedDeckId + "," + ontoDeckId);
}

function setupGlobalSearch() {
    const form = document.getElementById("globalSearch");
    const input = document.getElementById("globalSearchInput") as HTMLInputElement | null;
    if (!form || !input) {
        return;
    }
    // Opens the Browse window with every card that matches, across all decks.
    form.addEventListener("submit", (event) => {
        event.preventDefault();
        pycmd("search:" + input.value);
    });
}

// Press Ctrl+F (Cmd+F on a Mac) on the deck list to jump to the search box.
document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === "f") {
        const input = document.getElementById("globalSearchInput") as HTMLInputElement | null;
        if (input) {
            event.preventDefault();
            input.focus();
            input.select();
        }
    }
});
