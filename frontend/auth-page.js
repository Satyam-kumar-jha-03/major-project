(function () {
    'use strict';

    const API_BASE = window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost'
    ? 'http://127.0.0.1:5000'
    : 'https://major-project-3b49.onrender.com';
    const { showToast, renderUnifiedHeader } = window.RealyticsUI;
    const motion = window.RealyticsMotion;

    renderUnifiedHeader();
    motion?.bindMagneticButtons(document);
    motion?.bindToggleSquash(document);

    const emailInput = document.getElementById('email');
    const passwordInput = document.getElementById('password');
    const errorDiv = document.getElementById('errorMsg');
    const successDiv = document.getElementById('successMsg');
    const loginBtn = document.getElementById('loginBtn');
    const registerBtn = document.getElementById('registerBtn');

    function setError(msg) {
        errorDiv.textContent = msg;
        errorDiv.className = msg ? 'alert-box error' : 'alert-box';
    }

    if (loginBtn) {
        async function handleLogin() {
            const email = emailInput.value.trim();
            const password = passwordInput.value;
            const rememberMe = Boolean(document.getElementById('rememberMe')?.checked);

            setError('');
            if (!email || !password) {
                setError('Please enter your email and password.');
                return;
            }

            loginBtn.disabled = true;
            loginBtn.textContent = 'Signing in...';

            try {
                const res = await fetch(`${API_BASE}/api/login`, {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, password, rememberMe })
                });
                const data = await res.json();
                if (data.success) {
                    localStorage.setItem('realytics_token', data.token);
                    showToast('Signed in. Redirecting...', 'success');
                    setTimeout(() => { window.location.href = '/dashboard'; }, 600);
                } else {
                    setError(data.error || 'Authentication failed.');
                    loginBtn.disabled = false;
                    loginBtn.textContent = 'Proceed to Sign In';
                }
            } catch (_) {
                setError('Network error. Please try again.');
                loginBtn.disabled = false;
                loginBtn.textContent = 'Proceed to Sign In';
            }
        }

        loginBtn.addEventListener('click', handleLogin);
        passwordInput.addEventListener('keypress', (e) => { if (e.key === 'Enter') handleLogin(); });
        document.getElementById('forgotPasswordLink')?.addEventListener('click', (e) => {
            e.preventDefault();
            showToast('If an account exists for that email, a reset link has been sent.');
        });
    }

    if (registerBtn) {
        passwordInput.addEventListener('input', () => {
            const pw = passwordInput.value;
            let score = 0;
            if (pw.length >= 8) score++;
            if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score++;
            if (/[0-9]/.test(pw)) score++;
            if (/[^A-Za-z0-9]/.test(pw)) score++;

            const shades = ['var(--slate-600)', 'var(--slate-500)', 'var(--slate-400)', 'var(--confirm-bg)'];
            ['strengthBar1', 'strengthBar2', 'strengthBar3', 'strengthBar4'].forEach((id, i) => {
                const bar = document.getElementById(id);
                if (bar) bar.style.backgroundColor = i < score ? shades[score - 1] : 'var(--border-strong)';
            });

            const labels = ['Weak password', 'Fair password', 'Good password', 'Strong password'];
            document.getElementById('strengthText').textContent = pw.length === 0
                ? 'Use 8+ characters with uppercase, lowercase, numbers, and symbols'
                : labels[Math.max(0, score - 1)];
        });

        async function handleRegister() {
            const email = emailInput.value.trim();
            const password = passwordInput.value;

            setError('');
            if (successDiv) successDiv.className = 'alert-box';

            if (!email || !password) {
                setError('Please enter your email and password.');
                return;
            }
            if (password.length < 8) {
                setError('Password must be at least 8 characters long.');
                return;
            }

            registerBtn.disabled = true;
            registerBtn.textContent = 'Creating account...';

            try {
                const res = await fetch(`${API_BASE}/api/register`, {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, password })
                });
                const data = await res.json();
                if (data.success) {
                    localStorage.setItem('realytics_token', data.token);
                    if (successDiv) {
                        successDiv.textContent = 'Account created. Redirecting to dashboard...';
                        successDiv.className = 'alert-box success';
                    }
                    setTimeout(() => { window.location.href = '/dashboard'; }, 800);
                } else {
                    setError(data.error || 'Registration failed.');
                    registerBtn.disabled = false;
                    registerBtn.textContent = 'Confirm & Create Account';
                }
            } catch (_) {
                setError('Network error. Please try again.');
                registerBtn.disabled = false;
                registerBtn.textContent = 'Confirm & Create Account';
            }
        }

        registerBtn.addEventListener('click', handleRegister);
        passwordInput.addEventListener('keypress', (e) => { if (e.key === 'Enter') handleRegister(); });
    }

    emailInput?.focus();
})();