'''
Ethan Hymans
UCFID: 5102726
CAP5415 - Final Project
Image Colorization using CNN and UNET
'''
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from torchvision.transforms import ToTensor, Resize
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt
from torch.cuda import amp  # for mixed precision training --> maybe wont need

# Helper functions for color space conversions
from skimage.color import rgb2lab, lab2rgb
from skimage.metrics import peak_signal_noise_ratio as compare_psnr

def rgb_to_lab(img):
    """
    More careful RGB to LAB conversion
    """
    img = img.permute(1, 2, 0).numpy()
    # Ensure RGB values are in [0, 1]
    img = np.clip(img, 0, 1)
    
    # Only use 'invalid' for np.errstate
    with np.errstate(invalid='ignore'):
        lab = rgb2lab(img)
    lab = lab.astype('float32')
    
    L = lab[:, :, 0]
    ab = lab[:, :, 1:]
    
    # Ensure LAB values are in valid ranges
    L = np.clip(L, 0, 100)
    ab = np.clip(ab, -128, 127)
    
    return torch.from_numpy(L), torch.from_numpy(ab)

def lab_to_rgb(L_batch, ab_batch):
    """
    More robust LAB to RGB conversion with additional safeguards
    """
    L_batch = L_batch.cpu().numpy()
    ab_batch = ab_batch.cpu().numpy()
    rgb_images = []

    for i in range(L_batch.shape[0]):
        L = L_batch[i, 0, :, :]
        ab = ab_batch[i, :, :, :]
        ab = np.transpose(ab, (1, 2, 0))
        
        # Strictly enforce LAB ranges
        L = np.clip(L, 0, 100)  # L should be between 0 and 100
        ab = np.clip(ab, -128, 127)  # a and b should be between -128 and 127
        
        # Ensure the shape is correct
        lab = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
        
        # Add error handling for the conversion
        try:
            with np.errstate(invalid='ignore'):
                rgb = lab2rgb(lab)
                # Ensure valid RGB values
                rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
                rgb = np.clip(rgb, 0, 1)
        except Exception as e:
            print(f"Error in LAB to RGB conversion: {e}")
            # Fallback to grayscale if conversion fails
            rgb = np.stack([L/100] * 3, axis=-1)
            rgb = np.clip(rgb, 0, 1)
        
        rgb_images.append(rgb)

    rgb_images = np.stack(rgb_images, axis=0)
    rgb_images = torch.from_numpy(rgb_images).permute(0, 3, 1, 2)
    return rgb_images

def calculate_psnr(original_batch, colorized_batch):
    """
    Calculates PSNR for a batch of images.
    Returns the average PSNR over the batch.
    """
    mse = torch.mean((original_batch - colorized_batch) ** 2, dim=[1, 2, 3])  # MSE per image
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-8))  # PSNR per image
    return psnr.mean().item()  # Average PSNR over batch


class ColorizationDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        # Ensure the image is in [0, 1]
        img = img.clamp(0, 1)
        L, ab = rgb_to_lab(img)
        
        # further normalization
        L = np.clip(L, 0, 100)
        L = (L - 50) / 50  # Scale L to [-1, 1]
        
        ab = np.clip(ab, -128, 127)
        ab = ab / 128      # Scale ab to approximately [-1, 1]

        return L.unsqueeze(0), ab.permute(2, 0, 1)

# implementing a combined loss function L1 + MSE that could help preserve structural details better
class ColorizationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        # Add a smoothness term to encourage spatial coherence
        self.smoothness_weight = 0.1
        
    def forward(self, pred, target):
        # Add penalty for out-of-range predictions
        range_penalty = torch.mean(torch.relu(torch.abs(pred) - 1))  # Penalize values outside [-1,1]
        range_penalty_weight = 0.5  # Increase this weight

        l1_loss = self.l1(pred, target)
        mse_loss = self.mse(pred, target)
        # Add smoothness loss
        smoothness_loss = self.compute_smoothness_loss(pred)

        total_loss = 0.7 * l1_loss + 0.2 * mse_loss + 0.1 * smoothness_loss + range_penalty_weight * range_penalty
        return total_loss

    def compute_smoothness_loss(self, pred):
        # Compute gradients
        grad_x = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        grad_y = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
        return torch.mean(grad_x) + torch.mean(grad_y)
    

class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_dim, in_dim // 8, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_dim, in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.gamma      = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        inputs:
            x: input feature maps (B x C x W x H)
        returns:
            out: self-attention value + input feature
            attention: B x N x N (N is W*H)
        """
        m_batchsize, C, width, height = x.size()
        proj_query = self.query_conv(x).view(
            m_batchsize, -1, width * height
        ).permute(0, 2, 1)  # B x N x C
        proj_key = self.key_conv(x).view(
            m_batchsize, -1, width * height
        )  # B x C x N
        energy = torch.bmm(proj_query, proj_key)  # Batch matrix multiplication
        attention = self.softmax(energy)  # B x N x N
        proj_value = self.value_conv(x).view(
            m_batchsize, -1, width * height
        )  # B x C x N

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # B x C x N
        out = out.view(m_batchsize, C, width, height)
        out = self.gamma * out + x  # Residual connection

        return out

class UNetWithAttention(nn.Module):
    def __init__(self):
        super(UNetWithAttention, self).__init__()

        # Encoder (Downsampling)
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),  # Added BatchNorm
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),  # Added BatchNorm
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),  # Added BatchNorm
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),  # Added BatchNorm
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),  # Added BatchNorm
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),  # Added BatchNorm
            nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),  # Added BatchNorm
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),  # Added BatchNorm
            nn.ReLU(inplace=True),
        )
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck with self-attention
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=3, padding=1),
            nn.BatchNorm2d(1024),  # Added BatchNorm
            nn.ReLU(inplace=True),
            SelfAttention(1024),
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
            nn.BatchNorm2d(1024),  # Added BatchNorm
            nn.ReLU(inplace=True),
        )

        # Decoder (Upsampling) with BatchNorm
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            SelfAttention(512),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            SelfAttention(256),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            SelfAttention(128),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            SelfAttention(64),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Final Output Layer
        self.conv_last = nn.Sequential(
            nn.Conv2d(64, 2, kernel_size=1),
            nn.Tanh()  # Moved Tanh into the sequential block
        )

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoder with skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.dec4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.dec3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.dec2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.dec1(dec1)

        out = self.conv_last(dec1)
        return out


def train_model(model, train_loader, val_loader, test_dataset, num_epochs, device, criterion):
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    #scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3)
    
    # Replace the existing scheduler with cosine annealing
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # variables for early stopping
    patience = 10
    best_loss = float('inf')
    patience_counter = 0
    max_grad_norm = 1.0  # For gradient clipping

    # Lists to store training and validation losses
    train_losses = []
    val_losses = []

    # Ensure the output_images directory exists
    output_dir = 'output_images'
    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' does not exist. Please create it before running the code.")
        return

    # Select 5 fixed indices for visualization
    vis_indices = [0, 100, 200, 300, 400]  # Or any other indices you prefer
    vis_samples = []
    for idx in vis_indices:
        sample = test_dataset[idx]
        vis_samples.append(sample)

    best_psnr = 0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        total_train_images = 0
        for batch_idx, (L, ab) in enumerate(train_loader):
            L, ab = L.to(device, dtype=torch.float32), ab.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            pred_ab = model(L)
            loss = criterion(pred_ab, ab)
            loss.backward()
            # Add gradient clipping - 12/4/2024
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            train_loss += loss.item() * L.size(0)  # Multiply by batch size
            total_train_images += L.size(0)

            # Visualization code
            if (epoch + 1) % 5 == 0 and batch_idx < 5:
                # Get the fixed sample for this batch_idx
                vis_L, vis_ab = vis_samples[batch_idx]
                vis_L = vis_L.unsqueeze(0).to(device)  # Add batch dimension and move to device
                vis_ab = vis_ab.unsqueeze(0).to(device)  # Add batch dimension and move to device

                # Generate colorized output
                with torch.no_grad():
                    vis_pred_ab = model(vis_L)
                    # Clip predicted ab values to [-1, 1]
                    vis_pred_ab = torch.clamp(vis_pred_ab, -1.0, 1.0)
                    
                    # to ensure that values are within range - god this is such a pain
                    max_pred_ab = vis_pred_ab.max().item()
                    min_pred_ab = vis_pred_ab.min().item()
                    #print(f"Visualization - Predicted ab value range: [{min_pred_ab}, {max_pred_ab}]")            

                orig_img = lab_to_rgb((vis_L * 50 + 50), vis_ab * 128)[0].permute(1, 2, 0).cpu().numpy()
                colorized_img = lab_to_rgb((vis_L * 50 + 50), vis_pred_ab * 128)[0].permute(1, 2, 0).cpu().numpy()

                # Add explicit normalization
                orig_img = np.clip(orig_img, 0, 1)
                colorized_img = np.clip(colorized_img, 0, 1)

                gray_img = vis_L[0].squeeze().cpu().numpy()
                gray_img = np.clip(gray_img, -1, 1)  # If using normalized values
                gray_img = (gray_img + 1) / 2  # Convert from [-1,1] to [0,1]
                gray_img = np.stack((gray_img, gray_img, gray_img), axis=2)

                # Create a figure with subplots
                fig, axs = plt.subplots(1, 3, figsize=(12, 4))
                axs[0].imshow(gray_img, cmap='gray')
                axs[0].set_title('Grayscale')
                axs[0].axis('off')
                axs[1].imshow(colorized_img)
                axs[1].set_title('Colorized')
                axs[1].axis('off')
                axs[2].imshow(orig_img)
                axs[2].set_title('Original')
                axs[2].axis('off')

                # Save the figure
                img_filename = f'epoch_{epoch+1}_batch_{batch_idx+1}.png'
                img_path = os.path.join(output_dir, img_filename)
                plt.tight_layout()
                plt.savefig(img_path)
                plt.close()

        avg_train_loss = train_loss / total_train_images
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        val_psnr = 0
        total_images = 0
        with torch.no_grad():
            for batch_idx, (L, ab) in enumerate(val_loader):
                L, ab = L.to(device, dtype=torch.float32), ab.to(device, dtype=torch.float32)
                pred_ab = model(L)
                
                # Compute loss without clipping
                loss = criterion(pred_ab, ab)
                val_loss += loss.item() * L.size(0)  # Multiply by batch size
                
                
                # Clip predicted ab values to [-1, 1]
                pred_ab = torch.clamp(pred_ab, -1.0, 1.0)
                # Monitor predicted ab value ranges
                max_pred_ab = pred_ab.max().item()
                min_pred_ab = pred_ab.min().item()
                #print(f"Validation - Predicted ab value range: [{min_pred_ab}, {max_pred_ab}]")

                total_images += L.size(0)

                # Convert to RGB
                original_rgb = lab_to_rgb((L * 50 + 50), ab * 128)
                colorized_rgb = lab_to_rgb((L * 50 + 50), pred_ab * 128)

                # Clamp values to [0,1]
                original_rgb = original_rgb.clamp(0, 1)
                colorized_rgb = colorized_rgb.clamp(0, 1)

                # Calculate PSNR
                psnr = calculate_psnr(original_rgb, colorized_rgb)
                val_psnr += psnr * L.size(0)  # Accumulate total PSNR

        avg_val_loss = val_loss / total_images
        avg_val_psnr = val_psnr / total_images
        val_losses.append(avg_val_loss)

        #scheduler.step(avg_val_loss)
        scheduler.step()

        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'Training Loss: {avg_train_loss:.4f}')
        print(f'Validation Loss: {avg_val_loss:.4f}')
        print(f'Validation PSNR: {avg_val_psnr:.2f} dB')

        # Early stopping check
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
            if avg_val_psnr > best_psnr:
                best_psnr = avg_val_psnr
                torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    # Plot training and validation loss curves
    plt.figure()
    epochs = range(1, len(train_losses) + 1)  # Modified to use actual number of completed epochs
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    loss_plot_path = os.path.join(output_dir, 'loss_curves.png')
    plt.savefig(loss_plot_path)
    plt.close()


def evaluate_model(model, test_loader, device):
    model.eval()
    total_psnr = 0
    total_images = 0
    with torch.no_grad():
        for L, ab in test_loader:
            L, ab = L.to(device, dtype=torch.float32), ab.to(device, dtype=torch.float32)
            pred_ab = model(L)
            pred_ab = torch.clamp(pred_ab, -1.0, 1.0)
            # Monitor predicted ab value ranges
            max_pred_ab = pred_ab.max().item()
            min_pred_ab = pred_ab.min().item()
            #print(f"Evaluation - Predicted ab value range: [{min_pred_ab}, {max_pred_ab}]")

            # Convert to RGB
            original_rgb = lab_to_rgb((L * 50 + 50), ab * 128)
            colorized_rgb = lab_to_rgb((L * 50 + 50), pred_ab * 128)

            # Clamp values to [0,1]
            original_rgb = original_rgb.clamp(0, 1)
            colorized_rgb = colorized_rgb.clamp(0, 1)

            # Calculate PSNR
            psnr = calculate_psnr(original_rgb, colorized_rgb)
            total_psnr += psnr * L.size(0)
            total_images += L.size(0)

    average_psnr = total_psnr / total_images
    print(f'Average PSNR on test set: {average_psnr:.2f} dB')
    return average_psnr


if __name__ == '__main__':
    # Hyperparameters
    num_epochs = 40  # Adjust as needed
    batch_size = 16
    learning_rate = 1e-3

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Data root directory
    data_root = './data'  # You can change this to an absolute path if needed

    # Transformations
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])

    # Create new transforms for visualization/testing
    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])


    # Load CIFAR-10 dataset with automatic download
    try:
        train_dataset_raw = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        #test_dataset_raw = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
        test_dataset_raw = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_transform)       # uses the test_transform in order to save the images in their original orientation for better visualization in my report

    except Exception as e:
        print(f'Error loading CIFAR-10 dataset: {e}')
        exit(1)

    # Verify dataset lengths
    print(f'Number of training images: {len(train_dataset_raw)}')
    print(f'Number of test images: {len(test_dataset_raw)}')

    if len(train_dataset_raw) == 0 or len(test_dataset_raw) == 0:
        print('Dataset is empty. Please check if the dataset has been downloaded correctly.')
        exit(1)

    # Create custom datasets
    full_dataset = ColorizationDataset(train_dataset_raw)
    test_dataset = ColorizationDataset(test_dataset_raw)

    # Split into training and validation sets
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # Initialize the model
    model = UNetWithAttention().to(device)

    # Initialize the loss function
    criterion = ColorizationLoss()

    # Train the model (with criterion param)
    train_model(model, train_loader, val_loader, test_dataset, num_epochs, device, criterion)

    # Load the best model
    model.load_state_dict(torch.load('best_model.pth'))

    # Evaluate the model
    evaluate_model(model, test_loader, device)