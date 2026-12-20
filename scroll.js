// Streamlit은 화면이 맨 아래에 있으면 내용이 늘어날 때마다 따라 내려간다.
// 답변이 나올 때는 그대로 두고, 사용자가 펼친 순간에만 보던 위치를 지킨다.
// Streamlit 1.45.1의 내부 구조에 맞춘 코드라 버전을 올리면 다시 확인해야 한다.
(() => {
    // Streamlit은 크기 변화가 멈춘 뒤 0.1초 간격으로 위치를 판단한다.
    const SETTLE_MS = 400;
    const MAX_MS = 2500;
    const main = () => document.querySelector('[data-testid="stAppScrollToBottomContainer"]');
    let release = () => {};
    let following = false;

    // 크기가 안정될 때까지 화면을 지금 위치나 맨 아래에 붙여 둔다.
    function pin(box, toBottom) {
        release();
        following = toBottom;
        const start = performance.now();
        let changed = start;
        let height = box.scrollHeight;
        let frameId;

        release = () => {
            cancelAnimationFrame(frameId);
            delete box.scrollTop;
            release = () => {};
        };
        if (!toBottom) {
            // 그동안 Streamlit이 scrollTop을 바꾸지 못하게 한다. 사용자의 스크롤은 막지 않는다.
            const native = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTop");
            Object.defineProperty(box, "scrollTop", {
                configurable: true,
                get: native.get,
                set() {},
            });
        }

        (function frame() {
            const now = performance.now();
            if (box.scrollHeight !== height) {
                height = box.scrollHeight;
                changed = now;
            }
            // wheel은 자동 스크롤 애니메이션을 멈추고, scroll은 지금 위치를 다시 판단하게 한다.
            // 그때 맨 아래가 아니면 Streamlit이 따라 내려가기를 그만둔다.
            box.dispatchEvent(new Event("wheel"));
            if (toBottom) box.scrollTop = height;
            box.dispatchEvent(new Event("scroll"));

            if (now - changed < SETTLE_MS && now - start < MAX_MS) frameId = requestAnimationFrame(frame);
            else release();
        })();
    }

    document.addEventListener("click", ({ target }) => {
        const summary = target.closest('[data-testid="stChatMessage"] summary');
        const box = main();
        if (summary && box && !summary.parentElement.open) pin(box, false);
        if (target.closest('[data-testid="stChatInputSubmitButton"], .st-key-answer_queued') && box) pin(box, true);
    }, true);

    document.addEventListener("keydown", ({ key, shiftKey, isComposing, target }) => {
        if (key === "Enter" && !shiftKey && !isComposing && target.closest('[data-testid="stChatInput"]') && main()) pin(main(), true);
    }, true);

    // 맨 아래로 따라가는 중에 사용자가 직접 움직이면 바로 놓아준다.
    for (const type of ["wheel", "touchmove"]) {
        document.addEventListener(type, (event) => {
            if (event.isTrusted && following) release();
        }, { capture: true, passive: true });
    }
})();
