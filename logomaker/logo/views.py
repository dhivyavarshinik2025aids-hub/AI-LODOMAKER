import cv2
import tempfile
import os
import requests
import base64
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.conf import settings
from skimage.metrics import structural_similarity as ssim
from .models import GeneratedLogo


def login_view(request):
    if request.user.is_authenticated:
        return redirect('index')
    form = AuthenticationForm()
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('index')
    return render(request, 'logo/login.html', {'form': form})


def register_view(request):
    if request.user.is_authenticated:
        return redirect('index')
    form = UserCreationForm()
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('index')
    return render(request, 'logo/register.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')


@login_required(login_url='login')
def index(request):
    return render(request, 'logo/index.html')


@login_required(login_url='login')
def generate_logo(request):
    if request.method == 'POST':
        brand_name   = request.POST.get('brand_name')
        product_type = request.POST.get('product_type')
        personality  = request.POST.get('personality')
        colors       = request.POST.get('colors')
        style        = request.POST.get('style')

        prompt = (
            f"Professional logo for '{brand_name}', a {product_type} company. "
            f"Include a symbolic icon related to {product_type}. "
            f"Style: {style}. Colors: {colors}. Personality: {personality}. "
            f"Clean vector design, white background, no abstract shapes."
        )

        response = requests.post(
            "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
            headers={
                "Authorization": f"Bearer {settings.STABILITY_API_KEY}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={
                "text_prompts": [{"text": prompt, "weight": 1}],
                "cfg_scale": 7,
                "height": 1024,
                "width": 1024,
                "samples": 1,
                "steps": 30,
            }
        )

        data = response.json()
        image_b64 = data['artifacts'][0]['base64']

        # Save image to media folder
        os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
        import uuid
        filename = f"{uuid.uuid4().hex}.png"
        filepath = os.path.join(settings.MEDIA_ROOT, filename)
        with open(filepath, 'wb') as f:
            f.write(base64.b64decode(image_b64))

        image_url = settings.MEDIA_URL + filename

        GeneratedLogo.objects.create(
            brand_name=brand_name,
            product_type=product_type,
            image_url=image_url,
        )

        return render(request, 'logo/result.html', {
            'image_url': image_url,
            'brand_name': brand_name,
            'prompt': prompt,
        })

    return render(request, 'logo/index.html')


@login_required(login_url='login')
def compare_logos(request):
    context = {}

    if request.method == 'POST':
        file1 = request.FILES.get('logo1')
        file2 = request.FILES.get('logo2')

        if file1 and file2:
            def save_temp(uploaded_file):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                    for chunk in uploaded_file.chunks():
                        tmp.write(chunk)
                    return tmp.name

            path1 = save_temp(file1)
            path2 = save_temp(file2)

            img1_gray = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
            img2_gray = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
            img1_color = cv2.imread(path1)
            img2_color = cv2.imread(path2)

            # Resize to same size
            size = (256, 256)
            img1_gray = cv2.resize(img1_gray, size)
            img2_gray = cv2.resize(img2_gray, size)
            img1_color = cv2.resize(img1_color, size)
            img2_color = cv2.resize(img2_color, size)

            # 1. SSIM score
            ssim_score, _ = ssim(img1_gray, img2_gray, full=True)

            # 2. Histogram comparison (color)
            score_hist = 0
            for i in range(3):
                h1 = cv2.calcHist([img1_color], [i], None, [256], [0, 256])
                h2 = cv2.calcHist([img2_color], [i], None, [256], [0, 256])
                cv2.normalize(h1, h1)
                cv2.normalize(h2, h2)
                score_hist += cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
            hist_score = score_hist / 3

            # 3. ORB feature matching
            orb = cv2.ORB_create()
            kp1, des1 = orb.detectAndCompute(img1_gray, None)
            kp2, des2 = orb.detectAndCompute(img2_gray, None)
            orb_score = 0
            if des1 is not None and des2 is not None:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(des1, des2)
                good = [m for m in matches if m.distance < 50]
                orb_score = len(good) / max(len(kp1), len(kp2), 1)
                orb_score = min(orb_score, 1.0)

            # Weighted final score
            final_score = (ssim_score * 0.3) + (hist_score * 0.3) + (orb_score * 0.4)
            similarity = round(final_score * 100, 2)

            if similarity > 80:
                status = "Very Similar"
            elif similarity >= 50:
                status = "Moderately Similar"
            else:
                status = "Unique Logo"

            os.unlink(path1)
            os.unlink(path2)

            context = {'similarity': similarity, 'status': status}

    return render(request, 'logo/compare.html', context)
