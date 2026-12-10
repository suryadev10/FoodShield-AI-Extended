// FoodShield AI - Main JavaScript
// Premium version with enhanced interactions

document.addEventListener('DOMContentLoaded', function() {
    // Initialize any page-specific functionality
    console.log('FoodShield AI initialized');

    // Navbar scroll effect
    const navbar = document.querySelector('.navbar');
    let lastScroll = 0;

    window.addEventListener('scroll', function() {
        const currentScroll = window.pageYOffset;
        
        if (currentScroll > lastScroll && currentScroll > 100) {
            // Scrolling down - hide navbar
            navbar.style.transform = 'translateY(-100%)';
        } else {
            // Scrolling up - show navbar
            navbar.style.transform = 'translateY(0)';
        }
        lastScroll = currentScroll;
    });

    // Form submission enhancements
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('submit', function(e) {
            if (e.defaultPrevented) {
                return;
            }
            const submitBtn = form.querySelector('button[type="submit"]');
            if (submitBtn && submitBtn.dataset.customLoading !== 'true') {
                submitBtn.textContent = 'Processing...';
                submitBtn.disabled = true;
                // Add loading spinner effect
                submitBtn.style.cursor = 'not-allowed';
            }
        });
    });

    // Auto-hide alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(alert => {
        setTimeout(() => {
            alert.style.opacity = '0';
            setTimeout(() => alert.remove(), 300);
        }, 5000);
    });

    // Staggered animation on scroll
    const animatedElements = document.querySelectorAll('.feature-card, .category-card, .stat-item');
    
    const observerOptions = {
        threshold: 0.2,
        rootMargin: '0px 0px -50px 0px'
    };

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry, index) => {
            if (entry.isIntersecting) {
                setTimeout(() => {
                    entry.target.style.opacity = '1';
                    entry.target.style.transform = 'translateY(0)';
                }, index * 100);
            }
        });
    }, observerOptions);

    animatedElements.forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(30px)';
        el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
        observer.observe(el);
    });

    // Utility: Format confidence percentage
    function formatConfidence(value) {
        if (value === null || value === undefined) return '0%';
        return (parseFloat(value) * 100).toFixed(1) + '%';
    }

    // Utility: Get risk color class
    function getRiskColorClass(riskLevel) {
        const map = {
            'low': 'risk-low',
            'medium': 'risk-medium',
            'high': 'risk-high',
            'critical': 'risk-critical'
        };
        return map[riskLevel] || 'risk-unknown';
    }

    // Export for use in other modules
    window.FoodShield = {
        formatConfidence,
        getRiskColorClass
    };
});
// FoodShield AI - Dark Mode Toggle
document.addEventListener("DOMContentLoaded", function () {
    const toggle = document.getElementById("theme-toggle");

    if (!toggle) return;

    const savedTheme = localStorage.getItem("foodshield-theme");

    if (savedTheme === "dark") {
        document.body.classList.add("dark-mode");
    }

    updateButton();

    toggle.addEventListener("click", function () {
        document.body.classList.toggle("dark-mode");

        const theme = document.body.classList.contains("dark-mode")
            ? "dark"
            : "light";

        localStorage.setItem("foodshield-theme", theme);
        updateButton();
    });

    function updateButton() {
        const isDark = document.body.classList.contains("dark-mode");
        toggle.textContent = isDark ? "☀️" : "🌙";
        toggle.setAttribute(
            "aria-label",
            isDark ? "Switch to light mode" : "Switch to dark mode"
        );
    }
});

/* FOODSHIELD AI - AI CURSOR ANIMATION */
document.addEventListener("DOMContentLoaded", function () {
    if (window.matchMedia("(hover: none), (pointer: coarse), (prefers-reduced-motion: reduce)").matches) return;

    const dot = document.createElement("div");
    const ring = document.createElement("div");

    dot.className = "ai-cursor-dot";
    ring.className = "ai-cursor-ring";

    document.body.appendChild(dot);
    document.body.appendChild(ring);

    let mouseX = -100;
    let mouseY = -100;
    let ringX = -100;
    let ringY = -100;
    let lastParticle = 0;

    document.addEventListener("mousemove", function (e) {
        mouseX = e.clientX;
        mouseY = e.clientY;

        dot.style.left = mouseX + "px";
        dot.style.top = mouseY + "px";

        if (Date.now() - lastParticle > 35) {
            const particle = document.createElement("div");
            particle.className = "ai-cursor-particle";
            particle.style.left = mouseX + "px";
            particle.style.top = mouseY + "px";
            document.body.appendChild(particle);

            setTimeout(() => particle.remove(), 600);
            lastParticle = Date.now();
        }
    });

    function animateCursor() {
        ringX += (mouseX - ringX) * 0.18;
        ringY += (mouseY - ringY) * 0.18;

        ring.style.left = ringX + "px";
        ring.style.top = ringY + "px";

        requestAnimationFrame(animateCursor);
    }

    animateCursor();

    document.addEventListener("mouseover", function (e) {
        if (e.target.closest("a, button, input, select, textarea")) {
            ring.classList.add("cursor-hover");
        } else {
            ring.classList.remove("cursor-hover");
        }
    });
});

/* FOODSHIELD AI - SCROLL REVEAL ANIMATIONS */

document.addEventListener("DOMContentLoaded", function () {

    const revealElements = document.querySelectorAll(
        ".hero-container, .feature-card, .category-card, " +
        ".stat-item, .section-title, .upload-form-container, " +
        ".dart-category-card, .dart-about, .dart-notice, " +
        ".history-card, .result-card, .card"
    );

    revealElements.forEach(function (element, index) {
        element.classList.add("scroll-reveal");

        // Slight stagger for cards
        if (
            element.classList.contains("feature-card") ||
            element.classList.contains("category-card") ||
            element.classList.contains("stat-item") ||
            element.classList.contains("dart-category-card")
        ) {
            element.style.transitionDelay = (index % 4) * 100 + "ms";
        }
    });

    if (!("IntersectionObserver" in window)) {
        revealElements.forEach(el => el.classList.add("revealed"));
        return;
    }

    const observer = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
            if (entry.isIntersecting) {
                entry.target.classList.add("revealed");
                observer.unobserve(entry.target);
            }
        });
    }, {
        threshold: 0.12,
        rootMargin: "0px 0px -40px 0px"
    });

    revealElements.forEach(function (element) {
        observer.observe(element);
    });
});
