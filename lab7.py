import os
import sys
import shutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as tt
from torchvision.datasets import ImageFolder
from torchvision.utils import save_image, make_grid

# Настройка окружения
sns.set(style='darkgrid', font_scale=1.2)
plt.ioff()

# Диагностика
print("=" * 50)
print("ДИАГНОСТИКА СИСТЕМЫ")
print("=" * 50)
print(f"PyTorch версия: {torch.__version__}")
print(f"CUDA доступна: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("⚠️  CUDA недоступна. Используем CPU с оптимизациями:")
    torch.set_num_threads(8)
    if hasattr(torch.backends, 'mkl'):
        torch.backends.mkl.enabled = True

# Конфигурация для 2000 эпох
class Config:
    DATA_DIR = 'CAT_01'
    SAMPLE_DIR = 'generated_cats_2000_epochs'
    IMAGE_SIZE = 64
    BATCH_SIZE = 64
    LATENT_SIZE = 128
    STATS = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"🎯 Используемое устройство: {config.DEVICE}")
print(f"🚀 Обучение на 2000 эпох")

# Создание директорий
os.makedirs(config.SAMPLE_DIR, exist_ok=True)

# Датасет и DataLoader
def get_data_loader():
    transform = tt.Compose([
        tt.Resize(config.IMAGE_SIZE),
        tt.CenterCrop(config.IMAGE_SIZE),
        tt.ToTensor(),
        tt.Normalize(*config.STATS)
    ])
    
    train_ds = ImageFolder(config.DATA_DIR, transform=transform)
    train_dl = DataLoader(
        train_ds, 
        config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=0,
        pin_memory=False
    )
    return train_dl

# Утилиты
def denorm(img_tensors):
    return img_tensors * config.STATS[1][0] + config.STATS[0][0]

def to_device(data, device):
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

class DeviceDataLoader:
    def __init__(self, dl, device):
        self.dl = dl
        self.device = device

    def __iter__(self):
        for b in self.dl:
            yield to_device(b, self.device)

    def __len__(self):
        return len(self.dl)

# ИСПРАВЛЕННЫЕ МОДЕЛИ
def build_discriminator():
    model = nn.Sequential(
        # in: 3 x 64 x 64
        nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1, bias=False),
        nn.LeakyReLU(0.2, inplace=True),
        # out: 64 x 32 x 32

        nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.2, inplace=True),
        # out: 128 x 16 x 16

        nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.LeakyReLU(0.2, inplace=True),
        # out: 256 x 8 x 8

        nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(512),
        nn.LeakyReLU(0.2, inplace=True),
        # out: 512 x 4 x 4

        # УБИРАЕМ дополнительный слой чтобы избежать ошибки
        # nn.Conv2d(512, 1024, kernel_size=4, stride=2, padding=1, bias=False),
        # nn.BatchNorm2d(1024),
        # nn.LeakyReLU(0.2, inplace=True),
        # out: 1024 x 2 x 2 <- СЛИШКОМ МАЛЕНЬКИЙ РАЗМЕР!

        nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0, bias=False),
        # out: 1 x 1 x 1

        nn.Flatten(),
        nn.Sigmoid()
    )
    return model

def build_generator():
    model = nn.Sequential(
        # in: latent_size x 1 x 1
        nn.ConvTranspose2d(config.LATENT_SIZE, 512, kernel_size=4, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(512),
        nn.ReLU(True),
        # out: 512 x 4 x 4

        nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(True),
        # out: 256 x 8 x 8

        nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(True),
        # out: 128 x 16 x 16

        nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(True),
        # out: 64 x 32 x 32

        nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1, bias=False),
        nn.Tanh()
        # out: 3 x 64 x 64
    )
    return model

# Визуализация и сохранение
def save_samples(index, latent_tensors, generator):
    with torch.no_grad():
        fake_images = generator(latent_tensors)
        fake_images = fake_images * 0.5 + 0.5
        fake_images = fake_images.clamp(0, 1)
        
        filename = f"{config.SAMPLE_DIR}/epoch_{index:04d}.png"
        save_image(fake_images, filename, nrow=8, padding=2)
        if index % 100 == 0:
            print(f"💾 Сохранено: {filename}")

# Обучение с улучшенным прогресс-баром
def print_epoch_progress(epoch, total_epochs, loss_g, loss_d, time_elapsed=None):
    progress = epoch / total_epochs * 100
    bar_length = 30
    filled_length = int(bar_length * epoch // total_epochs)
    bar = '█' * filled_length + '░' * (bar_length - filled_length)
    
    time_info = f" | Время: {time_elapsed:.1f}s" if time_elapsed else ""
    
    print(f'\r🎯 Эпоха [{epoch:4d}/{total_epochs}] |{bar}| {progress:.1f}% '
          f'| Loss G: {loss_g:.4f} | Loss D: {loss_d:.4f}{time_info}', end='')

def train_gan(epochs=2000, lr=0.0002, save_every=50):
    # Инициализация моделей
    discriminator = build_discriminator().to(config.DEVICE)
    generator = build_generator().to(config.DEVICE)
    
    print(f"✅ Модели созданы и перемещены на {config.DEVICE}")
    print(f"📊 Параметры Discriminator: {sum(p.numel() for p in discriminator.parameters()):,}")
    print(f"📊 Параметры Generator: {sum(p.numel() for p in generator.parameters()):,}")
    
    # DataLoader
    train_dl = DeviceDataLoader(get_data_loader(), config.DEVICE)
    total_batches = len(train_dl)
    
    # Оптимизаторы с learning rate decay
    optim_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    optim_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    
    # Learning rate schedulers
    scheduler_d = torch.optim.lr_scheduler.StepLR(optim_d, step_size=200, gamma=0.8)
    scheduler_g = torch.optim.lr_scheduler.StepLR(optim_g, step_size=200, gamma=0.8)
    
    criterion = nn.BCELoss()
    
    # Фиксированный шум для отслеживания прогресса
    torch.manual_seed(42)
    fixed_latent = torch.randn(64, config.LATENT_SIZE, 1, 1, device=config.DEVICE)
    
    losses_g, losses_d = [], []
    
    print("🚀 НАЧАЛО ОБУЧЕНИЯ НА 2000 ЭПОХ")
    print("=" * 70)
    print("💡 Learning rate decay каждые 200 эпох")
    print("💡 Сохранение каждые 50 эпох")
    print("=" * 70)
    
    import time
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()
        loss_d_epoch = []
        loss_g_epoch = []
        
        for real_images, _ in train_dl:
            batch_size = real_images.size(0)
            
            # Обучение Дискриминатора
            optim_d.zero_grad()
            
            real_preds = discriminator(real_images)
            real_targets = torch.full((batch_size, 1), 0.9, device=config.DEVICE)
            real_loss = criterion(real_preds, real_targets)
            
            z = torch.randn(batch_size, config.LATENT_SIZE, 1, 1, device=config.DEVICE)
            fake_images = generator(z).detach()
            fake_preds = discriminator(fake_images)
            fake_targets = torch.zeros(batch_size, 1, device=config.DEVICE)
            fake_loss = criterion(fake_preds, fake_targets)
            
            loss_d = real_loss + fake_loss
            loss_d.backward()
            optim_d.step()
            loss_d_epoch.append(loss_d.item())
            
            # Обучение Генератора
            optim_g.zero_grad()
            
            z = torch.randn(batch_size, config.LATENT_SIZE, 1, 1, device=config.DEVICE)
            fake_images = generator(z)
            preds = discriminator(fake_images)
            targets = torch.ones(batch_size, 1, device=config.DEVICE)
            loss_g = criterion(preds, targets)
            
            loss_g.backward()
            optim_g.step()
            loss_g_epoch.append(loss_g.item())
        
        # Обновляем learning rate
        scheduler_d.step()
        scheduler_g.step()
        
        # Средние потери по эпохе
        avg_loss_g = np.mean(loss_g_epoch)
        avg_loss_d = np.mean(loss_d_epoch)
        losses_g.append(avg_loss_g)
        losses_d.append(avg_loss_d)
        
        epoch_time = time.time() - epoch_start_time
        
        # Обновляем прогресс эпохи
        if epoch % 20 == 0 or epoch <= 20 or epoch == epochs:
            current_lr = optim_g.param_groups[0]['lr']
            print_epoch_progress(epoch, epochs, avg_loss_g, avg_loss_d, epoch_time)
            print(f' | LR: {current_lr:.6f}')
        
        # Сохранение прогресса
        if epoch % save_every == 0 or epoch == epochs:
            save_samples(epoch, fixed_latent, generator)
    
    total_time = time.time() - start_time
    print(f"\n" + "=" * 70)
    print(f"🎉 ОБУЧЕНИЕ НА 2000 ЭПОХ ЗАВЕРШЕНО!")
    print(f"⏰ Общее время: {total_time/60:.1f} минут")
    print(f"💾 Результаты сохранены в: {config.SAMPLE_DIR}")
    print("=" * 70)
    
    return losses_g, losses_d, generator, discriminator

# Визуализация результатов для 2000 эпох
def plot_training_history(losses_g, losses_d):
    plt.figure(figsize=(20, 6))
    
    # Сглаживание для лучшей визуализации
    window = 20
    if len(losses_g) > window:
        smoothed_g = np.convolve(losses_g, np.ones(window)/window, mode='valid')
        smoothed_d = np.convolve(losses_d, np.ones(window)/window, mode='valid')
    
    plt.subplot(1, 3, 1)
    plt.plot(losses_g, 'r-', alpha=0.3, label='Generator (raw)')
    plt.plot(losses_d, 'b-', alpha=0.3, label='Discriminator (raw)')
    if len(losses_g) > window:
        plt.plot(range(window-1, len(losses_g)), smoothed_g, 'r-', linewidth=2, label='Generator (smoothed)')
        plt.plot(range(window-1, len(losses_d)), smoothed_d, 'b-', linewidth=2, label='Discriminator (smoothed)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Losses during 2000 Epochs Training')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(losses_g, 'r-', alpha=0.7, label='Generator')
    plt.plot(losses_d, 'b-', alpha=0.7, label='Discriminator')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Losses (Log Scale)')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # График последних 200 эпох для детального просмотра
    plt.subplot(1, 3, 3)
    if len(losses_g) > 200:
        plt.plot(range(len(losses_g)-200, len(losses_g)), losses_g[-200:], 'r-', label='Generator')
        plt.plot(range(len(losses_d)-200, len(losses_d)), losses_d[-200:], 'b-', label='Discriminator')
    else:
        plt.plot(losses_g, 'r-', label='Generator')
        plt.plot(losses_d, 'b-', label='Discriminator')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Last 200 Epochs')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history_2000_epochs.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ График обучения сохранен: training_history_2000_epochs.png")

def create_progress_comparison():
    epochs_to_show = [100, 200, 300, 400, 500, 600, 700, 800, 900, 2000]
    
    existing_epochs = []
    image_paths = []
    
    for epoch in epochs_to_show:
        path = f"{config.SAMPLE_DIR}/epoch_{epoch:04d}.png"
        if os.path.exists(path):
            image_paths.append(path)
            existing_epochs.append(epoch)
    
    if not image_paths:
        print("😱 Нет сохраненных изображений!")
        return
    
    fig, axes = plt.subplots(2, 5, figsize=(25, 10))
    fig.suptitle("Прогресс обучения DCGAN за 2000 эпох 🐱", fontsize=28, fontweight='bold', y=1.02)
    
    for i, (img_path, epoch) in enumerate(zip(image_paths, existing_epochs)):
        row = i // 5
        col = i % 5
        img = plt.imread(img_path)
        axes[row, col].imshow(img)
        axes[row, col].set_title(f"Эпоха {epoch}", fontsize=16, pad=10)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)
    plt.savefig('DCGAN_2000_epochs_progress.jpg', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✅ Создано сравнение прогресса за 2000 эпох")

# Архивация результатов
def create_archive():
    shutil.make_archive(config.SAMPLE_DIR, 'zip', config.SAMPLE_DIR)
    print(f"📦 Архив создан: {config.SAMPLE_DIR}.zip")

# Основной блок выполнения
if __name__ == "__main__":
    print("=" * 70)
    print("DCGAN - ОБУЧЕНИЕ НА 2000 ЭПОХ")
    print("=" * 70)
    
    # Запуск обучения на 2000 эпох
    losses_g, losses_d, generator, discriminator = train_gan(
        epochs=2000, 
        lr=0.0002, 
        save_every=50
    )
    
    # Визуализация прогресса
    print("\n📊 Создание визуализаций...")
    plot_training_history(losses_g, losses_d)
    create_progress_comparison()
    
    # Создание архива
    print("\n📦 Архивирование результатов...")
    create_archive()
    
    # Сохраняем финальные модели
    torch.save(generator.state_dict(), 'generator_2000_epochs.pth')
    torch.save(discriminator.state_dict(), 'discriminator_2000_epochs.pth')
    
    print("\n" + "=" * 70)
    print("🎉 ВСЕ ЗАДАЧИ ВЫПОЛНЕНЫ!")
    print(f"💾 Папка с результатами: {config.SAMPLE_DIR}")
    print(f"📦 Архив: {config.SAMPLE_DIR}.zip")
    print("📊 Графики: training_history_2000_epochs.png, DCGAN_2000_epochs_progress.jpg")
    print("🤖 Модели: generator_2000_epochs.pth, discriminator_2000_epochs.pth")
    print("=" * 70)
