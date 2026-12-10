// FoodShield AI - Main JavaScript

document.addEventListener('DOMContentLoaded', function () {
    // Theme toggle persistence (light / dark theme)
    const toggle = document.getElementById('theme-toggle');
    const toggleLabel = document.getElementById('themeToggleLabel');

    function updateThemeButton() {
        if (!toggle) return;
        const isDark = document.body.classList.contains('dark-mode');
        if (toggleLabel) {
            toggleLabel.textContent = isDark ? 'Light Theme' : 'Dark Theme';
        }
        toggle.setAttribute(
            'aria-label',
            isDark ? 'Switch to light theme' : 'Switch to dark theme'
        );
        toggle.setAttribute('aria-pressed', isDark ? 'true' : 'false');
    }

    if (toggle) {
        const savedTheme = localStorage.getItem('foodshield-theme');
        if (savedTheme === 'dark') {
            document.body.classList.add('dark-mode');
        }
        updateThemeButton();

        toggle.addEventListener('click', function () {
            document.body.classList.toggle('dark-mode');
            const theme = document.body.classList.contains('dark-mode')
                ? 'dark'
                : 'light';
            localStorage.setItem('foodshield-theme', theme);
            updateThemeButton();
        });
    }

    // Form submission loading indicator (respects custom form handlers)
    const forms = document.querySelectorAll('form');
    forms.forEach(function (form) {
        form.addEventListener('submit', function (e) {
            if (e.defaultPrevented) {
                return;
            }
            const submitBtn = form.querySelector('button[type="submit"]');
            if (submitBtn && submitBtn.dataset.customLoading !== 'true') {
                submitBtn.textContent = 'Processing...';
                submitBtn.disabled = true;
                submitBtn.style.cursor = 'not-allowed';
            }
        });
    });

    // Auto-hide transient alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(function (alert) {
        setTimeout(function () {
            alert.style.opacity = '0';
            setTimeout(function () { alert.remove(); }, 300);
        }, 5000);
    });

    // Subtle scroll-reveal for cards
    const revealElements = document.querySelectorAll(
        '.hero-container, .feature-card, .category-card, ' +
        '.stat-item, .section-title, .upload-form-container, ' +
        '.dart-category-card, .dart-about, .dart-notice, ' +
        '.history-card, .result-card, .card'
    );

    revealElements.forEach(function (element, index) {
        element.classList.add('scroll-reveal');
        if (
            element.classList.contains('feature-card') ||
            element.classList.contains('category-card') ||
            element.classList.contains('stat-item') ||
            element.classList.contains('dart-category-card')
        ) {
            element.style.transitionDelay = (index % 4) * 60 + 'ms';
        }
    });

    if (!('IntersectionObserver' in window)) {
        revealElements.forEach(function (el) { el.classList.add('revealed'); });
    } else {
        const observer = new IntersectionObserver(function (entries) {
            entries.forEach(function (entry) {
                if (entry.isIntersecting) {
                    entry.target.classList.add('revealed');
                    observer.unobserve(entry.target);
                }
            });
        }, {
            threshold: 0.08,
            rootMargin: '0px 0px -30px 0px'
        });

        revealElements.forEach(function (element) {
            observer.observe(element);
        });
    }

    // Shared utilities
    function formatConfidence(value) {
        if (value === null || value === undefined) return '0%';
        return (parseFloat(value) * 100).toFixed(1) + '%';
    }

    function getRiskColorClass(riskLevel) {
        const map = {
            low: 'risk-low',
            medium: 'risk-medium',
            high: 'risk-high',
            critical: 'risk-critical'
        };
        return map[riskLevel] || 'risk-unknown';
    }

    window.FoodShield = {
        formatConfidence: formatConfidence,
        getRiskColorClass: getRiskColorClass
    };
});
