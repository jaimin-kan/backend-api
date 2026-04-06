import time
from turtle import fd
from loguru import logger
import numpy as np
import os
import cv2
import itertools
import time
import concurrent.futures



MID_HEIGHT=1200
KERNEL=None
TEMPLATE_IMG_SHAPE=None
MIN_FID_KERNEL=None
MIN_FID_POS=None
DELETE_LASER_MARKS=False

def preprocess_b_image(img):
	img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	
	if DELETE_LASER_MARKS:
		img[img <= 120] = 255
		img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
		_, img = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY)
  
	gray_f32 = img.astype(np.float32)
	clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(16, 16))
	boost = clahe.apply((gray_f32).astype(np.uint8))
	#invert colors
	inv_img = (255-boost)
	return inv_img

def preprocess_gray_image(img, low=0, high=220, use_adaptive=False):
	# Accept BGR or grayscale input, return single-channel mask
	if img.ndim == 3:
		gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	else:
		gray = img

	if use_adaptive:
		blur = cv2.GaussianBlur(gray, (5, 5), 0)
		mask = cv2.adaptiveThreshold(
			blur,
			255,
			cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
			cv2.THRESH_BINARY,
			31,
			5,
		)
	else:
		mask = cv2.inRange(gray, low, high)

	return mask

def rotate_and_scale_template(template, angle, scale,borderValue=-1.0):
	h, w = template.shape[:2]
	# Scale first
	new_h, new_w = int(h * scale), int(w * scale)
	scaled = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
	# Compute rotation matrix
	center = (new_w // 2, new_h // 2)
	M = cv2.getRotationMatrix2D(center, angle, 1.0)
	# Calculate bounding box for rotated image
	abs_cos = abs(M[0,0])
	abs_sin = abs(M[0,1])
	bound_w = int(new_h * abs_sin + new_w * abs_cos)
	bound_h = int(new_h * abs_cos + new_w * abs_sin)
	# Adjust rotation matrix to fit entire image
	M[0,2] += (bound_w/2) - center[0]
	M[1,2] += (bound_h/2) - center[1]
	# Rotate with fill value -1
	rotated = cv2.warpAffine(scaled, M, (bound_w, bound_h), flags=cv2.INTER_LINEAR, borderValue=borderValue)
	return rotated

def rotate_and_scale_points(points, angle, scale, image_shape):
	"""
	Applies the same scaling and rotation transformation to a set of 2D points
	that the `rotate_and_scale_template` function applies to an image.

	Args:
		points (array-like): A list or NumPy array of points, where each
							 point is a list/tuple of (x, y) coordinates.
		angle (float): The angle of rotation in degrees (counter-clockwise).
		scale (float): The scaling factor, same as used for the image.
		image_shape (tuple): The shape of the original image (h, w) that the
							 points belong to.

	Returns:
		numpy.ndarray: An array of transformed points with shape (N, 2),
					   where N is the number of input points.
	"""
	# Ensure points is a NumPy array for vectorized operations.
	points = np.asarray(points, dtype=float)

	# 1. Replicate dimension calculations from the image function
	# This gives us the dimensions of the intermediate (scaled) image.
	h, w = image_shape[:2]
	new_h, new_w = int(h * scale), int(w * scale)

	# 2. Scale the input points
	# This is the geometric equivalent of cv2.resize on the coordinates.
	scaled_points = points * scale

	# 3. Recreate the exact same affine transformation matrix (M).
	# This matrix combines rotation and the final translation.

	# a. Get the initial rotation matrix around the center of the scaled image.
	# We use integer division `//` to match the original function's `center`.
	center = (new_w // 2, new_h // 2)
	M = cv2.getRotationMatrix2D(center, angle, 1.0)

	# b. Calculate the dimensions of the final output canvas.
	abs_cos = abs(M[0, 0])
	abs_sin = abs(M[0, 1])
	bound_w = int(new_h * abs_sin + new_w * abs_cos)
	bound_h = int(new_h * abs_cos + new_w * abs_sin)

	# c. Add the translation component to the matrix. This accounts for
	# moving the rotated object to the center of the new, larger canvas.
	M[0, 2] += (bound_w / 2) - center[0]
	M[1, 2] += (bound_h / 2) - center[1]

	# 4. Apply the final affine transformation to the scaled points.
	# We use homogeneous coordinates [x, y, 1] to apply the transformation.
	# `np.c_` adds a column of ones to the (N, 2) array of points.
	num_points = scaled_points.shape[0]
	homogeneous_points = np.c_[scaled_points, np.ones(num_points)] # Shape: (N, 3)

	# The transformation is a matrix-vector product.
	# M is (2, 3) and homogeneous_points.T is (3, N).
	# The result is (2, N), which we transpose back to (N, 2).
	transformed_points = np.dot(M, homogeneous_points.T).T
	# logger.info(f"Transformed points: {transformed_points}")
	return transformed_points,(bound_w, bound_h)

def get_kernel(template_path):
	template_img = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
	template_img = cv2.rotate(template_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
	
	kernel=np.zeros_like(template_img)
	kernel[template_img==147]=-0.5
	kernel[template_img==255]=0.0
	kernel[(template_img==0) | (template_img==200)]=1.0

	#weight two extra cross to ignore laser marks
	h=kernel.shape[0]
	w=kernel.shape[1]
	kernel[int(0.93*h):h,int(0.03*w):int(0.1*w)]=kernel[int(0.93*h):h,int(0.03*w):int(0.1*w)]*2.0
	kernel[0:int(0.07*h),int(0.85*w):int(0.95*w)]=kernel[0:int(0.07*h),int(0.85*w):int(0.95*w)]*2.0
	
	return kernel

def get_min_fid_kernel(template_path):
	template_img = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
	kernel=np.zeros_like(template_img)
	kernel[template_img==255]=-0.5
	kernel[template_img!=255]=1.0
	return kernel

def init_kernels(template_path,min_fid_template_path):
	global MIN_FID_KERNEL, KERNEL, MIN_FID_POS, TEMPLATE_IMG_SHAPE
	if not os.path.exists(template_path):
		logger.error(f"Template path {template_path} does not exist.")
		raise FileNotFoundError(f"Template path {template_path} does not exist.")
	if not os.path.exists(min_fid_template_path):
		logger.error(f"Min fid template path {min_fid_template_path} does not exist.")
		raise FileNotFoundError(f"Min fid template path {min_fid_template_path} does not exist.")
	KERNEL = get_kernel(template_path)
	MIN_FID_POS, TEMPLATE_IMG_SHAPE = get_min_fid_loc(template_path)
	MIN_FID_KERNEL = get_min_fid_kernel(min_fid_template_path)

def get_max_val(b_postpro,kernel_transformed):
	response=cv2.filter2D(b_postpro.astype(np.float32), -1, kernel_transformed, borderType=cv2.BORDER_CONSTANT)

	#hollow response where kernel center would be outside image
	kh, kw = kernel_transformed.shape
	h, w = b_postpro.shape
	y_start = kh // 2
	y_end = h - (kh - kh // 2)
	x_start = kw // 2
	x_end = w - (kw - kw // 2)
	mask = np.zeros_like(response, dtype=bool)
	mask[y_start:y_end, x_start:x_end] = True
	response[~mask] = 0	
 
	response=response/(kh*kw)
	
	max_val = np.max(response)
	max_pos = np.unravel_index(np.argmax(response), response.shape)
	return max_val, max_pos

def process_scale_angle(scale, angle, kernel, b_proc):
	kernel_transformed = rotate_and_scale_template(kernel, angle, scale)
	max_val, max_pos = get_max_val(b_proc, kernel_transformed)
	d={"max_val": max_val, "max_pos": max_pos, "temp_scale": scale, "temp_angle": angle}
	return d

def find_template_pos(b_img,kernel,preprocessing_function=preprocess_b_image):
	b_proc = preprocessing_function(b_img)
	b_proc = b_proc/np.max(b_proc)
	h_b = b_img.shape[0]
	
	scale_min = 1.14*h_b / 6000
	scale_max = 1.18*h_b / 6000
	scales = np.arange(scale_min, scale_max, 0.0005)
	angles = np.arange(-1.5, 1.5, 0.5)
	results = []
	# Search over scale, angle, x, y
	# counter=0
	# total=len(scales)*len(angles)
	logger.info("Searching for best template match...")
	# Search over scale, angle, x, y
	results = []
	with concurrent.futures.ThreadPoolExecutor() as executor:
		futures = [
			executor.submit(process_scale_angle, scale, angle, kernel, b_proc)
			for scale in scales
			for angle in angles
		]
		for future in concurrent.futures.as_completed(futures):
			result = future.result()
			if result is not None:
				results.append(result)
	# get max max_val in results
	best_result = max(results, key=lambda x: x["max_val"])
	# logger.info(f"Best match score: {best_result['max_val']:.4f} at position {best_result['max_pos']} with scale {best_result['temp_scale']:.4f} and angle {best_result['temp_angle']:.2f}")
	return best_result

def get_min_fid_loc(template_path, rotate=True):
	# get the locations of mini fiducials in the main template image
	template_img = cv2.imread(template_path,  cv2.IMREAD_COLOR)
	if rotate:
		template_img = cv2.rotate(template_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
	
	b = template_img[:, :, 0]
	g = template_img[:, :, 1]
	r = template_img[:, :, 2]
	min_fids_mask = ((b == 0) & (r == 0) & (g >= 200)).astype(np.uint8) * 255
	
	#get mini fid positions
	#filter pixels with value 200 (original green)
	num_labels, labels_im = cv2.connectedComponents(min_fids_mask)
	logger.info(f"Found {num_labels - 1} mini fiducials in the template.")
	min_fids=[]

	for label in range(1, num_labels):
		ys, xs = np.where(labels_im == label)
		# logger.info(f"Mini fiducial {label}: x {xs} y {ys} pixels")
		if len(xs) == 0 or len(ys) == 0:
			logger.warning(f"Mini fiducial {label} has no pixels, skipping.")
		
		centroid_x = xs[-1]
		centroid_y = ys[-1]
		min_fids.append((centroid_x, centroid_y))
	
	if rotate:
		#oreder fiducials (left to right) top 1 2 3 , bottom 4 5 6
		ysorted=sorted(min_fids,key=lambda x: x[1])
		top=ysorted[0:len(ysorted)//2]
		bottom=ysorted[len(ysorted)//2:len(ysorted)]
		top=sorted(top,key=lambda x: x[0])
		bottom=sorted(bottom,key=lambda x: x[0])
		ordered_fids=top+bottom
	else:
		xsorted=sorted(min_fids,key=lambda x: x[0])
		left=xsorted[0:len(xsorted)//2]
		right=xsorted[len(xsorted)//2:len(xsorted)]
		left=sorted(left,key=lambda x: x[1])
		right=sorted(right,key=lambda x: x[1])
		ordered_fids=right+left
     
	return ordered_fids,template_img.shape


def get_min_fid_estimated_loc(estimation_res):
	min_fids,(bound_w, bound_h)=rotate_and_scale_points(MIN_FID_POS, estimation_res["temp_angle"], estimation_res["temp_scale"], TEMPLATE_IMG_SHAPE)
	row, col = estimation_res["max_pos"]
	
	
	# Compute top-left so that the center of the kernel is at (row, col)
	top_left_x = round(col-bound_w//2)
	top_left_y = round(row-bound_h//2)
	
	#shift min fid loc to image loc
	image_fid_locs=[]
	for fid in min_fids:
		image_fid_locs.append((fid[0]+top_left_x,fid[1]+top_left_y))
	return image_fid_locs

def get_fid_crops_locations(b_img,min_fid_kernel,fid_locs,scale,search_area_factor=4):
	# crop around fid locs return list of crops and locations
	fid_locations=[]
	bh, bw = b_img.shape[:2]
	crop_size = int(search_area_factor * min_fid_kernel.shape[0] * scale)
	for fid in fid_locs:
		x, y = int(fid[0]), int(fid[1])
		x1 = max(0, x - crop_size // 2)
		y1 = max(0, y - crop_size // 2)
		x2 = min(bw, x + crop_size // 2)
		y2 = min(bh, y + crop_size // 2)
		fid_locations.append((x1, y1, x2, y2))
	return fid_locations

def preprocess_min_fid_image(img,clip_limit=5.0,tile_grid_size=(16,16)):
	img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	gray_f32 = img.astype(np.float32)
	clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
	boost = clahe.apply((gray_f32).astype(np.uint8))
	#invert colors
	inv_img = (255-boost)
	
	return inv_img

def find_min_fid_in_crop(crop,min_fid_kernel_transformed,clip_limit=5.0,tile_grid_size=(16,16)):
	b_postpro = preprocess_min_fid_image(crop,clip_limit=clip_limit,tile_grid_size=tile_grid_size)
	b_postpro = b_postpro/np.max(b_postpro)
	
	max_val, max_pos = get_max_val(b_postpro, min_fid_kernel_transformed)
	return {"max_val": max_val, "max_pos": max_pos}

def get_crosses_extensive(img_path,scan_type=None,shrink_size=MID_HEIGHT):
	logger.info(f"Starting template fiducial detection")
	if KERNEL is None or MIN_FID_KERNEL is None:
		logger.error("Kernels not initialized. Call init_kernels() first.")
		raise ValueError("Kernels not initialized. Call init_kernels() first.")
	b_img = cv2.imread(img_path)
	b_r_img = cv2.resize(b_img, (round(b_img.shape[1] * shrink_size / b_img.shape[0]), shrink_size))
	
	if scan_type:
		if scan_type.lower() == "h&e":
			preprocessing_function = preprocess_b_image
		elif scan_type.lower() == "unstained":
			preprocessing_function = preprocess_gray_image
	else:
		logger.warning("No scan type provided, defaulting to B-channel preprocessing.")
		preprocessing_function = preprocess_b_image

	res=find_template_pos(b_r_img,KERNEL.copy(),preprocessing_function=preprocessing_function)
	min_fid_es=get_min_fid_estimated_loc(res)

	fid_locations = get_fid_crops_locations(b_r_img,MIN_FID_KERNEL.copy(),min_fid_es,res['temp_scale'],search_area_factor=4)
 
	#transform locations of crops to original image
	scale_factor=b_img.shape[0]/b_r_img.shape[0]
	fid_locations_big=[]
	fid_crops=[]
	for loc in fid_locations:
		x1, y1, x2, y2 = loc
		fid_locations_big.append((int(x1 * scale_factor), int(y1 * scale_factor), int(x2 * scale_factor), int(y2 * scale_factor)))
		fid_crops.append(b_img[int(y1 * scale_factor):int(y2 * scale_factor), int(x1 * scale_factor):int(x2 * scale_factor)])
  
	min_fid_kernel_transformed = rotate_and_scale_template(MIN_FID_KERNEL.copy(), res['temp_angle'], res['temp_scale']*scale_factor)
	final_min_fid_locs=[]
	for i, (crop, loc) in enumerate(zip(fid_crops, fid_locations_big)):
		min_res=find_min_fid_in_crop(crop,min_fid_kernel_transformed)
		loc_x=loc[0]+min_res['max_pos'][1]
		loc_y=loc[1]+min_res['max_pos'][0]
		final_min_fid_locs.append((loc_x,loc_y))
		logger.info(f"Min fid match score: {min_res['max_val']:.4f} at position {min_res['max_pos']}")
	
	save_contours(b_img, final_min_fid_locs, titles=["Detected Mini Fiducials"], checked=True, file_name=img_path.replace(".png","_min_fiducials.png"))
	
	for i,fid in enumerate(final_min_fid_locs):
		logger.info(f"Final Mini Fiducial {i+1}: x,y: {fid[0]},{fid[1]} pixels")
	return final_min_fid_locs


def save_contours(img, contours, titles=["image"], checked=False, file_name=""):
	if contours is None or len(contours) == 0:
		print("No contours found")
		return None

	only_top_4 = len(contours)

	# determine crop size
	scalefactor = img.shape[0] / 6000.0
	w = h = max(20, int(250 * scalefactor))  # clamp a minimum size

	# prepare output base and extension
	if not file_name:
		base = "contour"
		ext = ".png"
	else:
		base, ext = os.path.splitext(file_name)
		if ext == "":
			ext = ".png"

	out_dir = os.path.dirname(base)
	if out_dir:
		os.makedirs(out_dir, exist_ok=True)

	saved_files = []
	for i in range(only_top_4):
		c = contours[i]
		x, y = int(c[0]), int(c[1])

		top = max(int(y - h // 2), 0)
		bottom = min(int(y + h // 2), img.shape[0])
		left = max(int(x - w // 2), 0)
		right = min(int(x + w // 2), img.shape[1])

		# extract crop from original image
		crop = img[top:bottom, left:right].copy()
		if crop.size == 0:
			crop_resized = np.full((h, w, 3), (0, 0, 0), dtype=np.uint8)
		else:
			if crop.ndim == 2:
				crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
			crop_resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)

		outpath = f"{base}_{i+1}{ext}"
		cv2.imwrite(outpath, crop_resized)
		saved_files.append(outpath)

	return saved_files

def clean_mask_with_crosses(mask, cross_res, template_cross_centers, template_setting):
	logger.info("=== clean_mask_with_crosses: start ===")
	logger.info(
		"Mask: shape=%s, dtype=%s | cross_res=%d points | template_cross_centers=%d points",
		getattr(mask, "shape", None),
		getattr(mask, "dtype", None),
		len(cross_res),
		len(template_cross_centers),
	)

	# 1. Get inner bounds from template settings
	left, right, top, bottom = get_template_inner_bounds(template_setting)
	logger.info(
		"Initial template inner bounds: left=%s, right=%s, top=%s, bottom=%s",
		left, right, top, bottom
	)

	# 2. Clamp bounds to fiducial locations (in template coords)
	min_left   = min(pt[0] for pt in template_cross_centers)
	max_right  = max(pt[0] for pt in template_cross_centers)
	min_top    = min(pt[1] for pt in template_cross_centers)
	max_bottom = max(pt[1] for pt in template_cross_centers)

	logger.info(
		"Template fiducial extents: min_left=%s, max_right=%s, min_top=%s, max_bottom=%s",
		min_left, max_right, min_top, max_bottom
	)

	left   = max(left,  min_left)
	right  = min(right, max_right)
	top    = max(top,   min_top)
	bottom = min(bottom, max_bottom)

	logger.info(
		"Clamped inner bounds: left=%s, right=%s, top=%s, bottom=%s",
		left, right, top, bottom
	)

	# 3. Build homography from template coords -> image coords
	dst_pts = np.array(cross_res, dtype=np.float32)           # image coords
	src_pts = np.array(template_cross_centers, dtype=np.float32)  # template coords
	logger.info("src_pts (template) shape=%s, dst_pts (image) shape=%s", src_pts.shape, dst_pts.shape)

	M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
	logger.info("Homography matrix M:\n%s", M)

	# 4. Define inner rectangle in template coords
	template_corners = np.array(
		[
			[left, top],
			[right, top],
			[right, bottom],
			[left, bottom]
		],
		dtype=np.float32
	)
	logger.info("Template corners (template space): %s", template_corners.tolist())

	# 5. Transform corners to image coords
	transformed_corners = cv2.perspectiveTransform(
		np.array([template_corners]), M
	)[0]
	pts = transformed_corners.astype(np.int32)
	logger.info("Transformed corners (image space, int): %s", pts.tolist())

	# 6. Build polygon mask for inside region
	mask = mask.copy()
	mask_inside = np.zeros_like(mask, dtype=np.uint8)
	logger.info(
		"mask_inside created: shape=%s, dtype=%s",
		mask_inside.shape, mask_inside.dtype
	)

	cv2.fillPoly(mask_inside, [pts], 255)
	logger.info("mask_inside polygon filled.")

	# 7. Set area outside polygon to 255 (white)
	before_nonzero = np.count_nonzero(mask != 255)
	mask[mask_inside == 0] = 255
	after_nonzero = np.count_nonzero(mask != 255)
	logger.info(
		"Mask cleaned: non-255 pixels before=%d, after=%d",
		before_nonzero, after_nonzero
	)

	logger.info("=== clean_mask_with_crosses: end ===")
	return mask

def get_template_inner_bounds(template_setting):
	template_path = f"{template_setting['folder']}/template.png"
	template_img = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
	bw_img = cv2.threshold(template_img, 127, 255, cv2.THRESH_BINARY)[1]
	center_point = (template_img.shape[1] // 2, template_img.shape[0] // 2)
 
	#Go from center to max left, right, up, down, with thickness 20% of image width, to find first black pixels
	thickness = int(0.2 * template_img.shape[1])
	left = center_point[0]
	for x in range(center_point[0], 0, -1):
		if np.any(bw_img[center_point[1]-thickness//2:center_point[1]+thickness//2, x] == 0):
			left = x
			break
	right = center_point[0]
	for x in range(center_point[0], template_img.shape[1]):
		if np.any(bw_img[center_point[1]-thickness//2:center_point[1]+thickness//2, x] == 0):
			right = x
			break
	top = center_point[1]
	for y in range(center_point[1], 0, -1):
		if np.any(bw_img[y, center_point[0]-thickness//2:center_point[0]+thickness//2] == 0):
			top = y
			break
	bottom = center_point[1]
	for y in range(center_point[1], template_img.shape[0]):
		if np.any(bw_img[y, center_point[0]-thickness//2:center_point[0]+thickness//2] == 0):
			bottom = y
			break
	return left, right, top, bottom