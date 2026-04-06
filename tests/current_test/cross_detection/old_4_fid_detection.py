from loguru import logger
import numpy as np
import os
import cv2
import itertools

METHODS=["center","center_rec","center_true_rec"]
METHOD=METHODS[2]

def test_if_crosses(cnts,c_key="center"):
	if len(cnts)==4:
		centers=[]
		for i in range(len(cnts)):
			c=cnts[i]
			center=(round(c[c_key][0]), round(c[c_key][1]))
			center=np.array(center)
			centers.append(center)
		
		def get_dists(vec):
			dists=[]
			dists.append(np.linalg.norm(vec[0]-vec[1]))
			dists.append(np.linalg.norm(vec[0]-vec[2]))
			dists.append(np.linalg.norm(vec[2]-vec[3]))
			dists.append(np.linalg.norm(vec[1]-vec[3]))
			return dists,np.array([dists[0]/dists[1],dists[0]/dists[2],dists[0]/dists[3]])

		def get_angle(a,b,c):
			ba = a - b
			bc = c - b
			cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
			angle = np.arccos(cosine_angle)
			return np.degrees(angle)

		def get_angles(vec):
			angels=[]
			angels.append(get_angle(vec[2],vec[0],vec[1]))
			angels.append(get_angle(vec[0],vec[1],vec[3]))
			angels.append(get_angle(vec[1],vec[3],vec[2]))
			angels.append(get_angle(vec[3],vec[2],vec[0]))
			return angels

		_,dists_rel=get_dists(centers)
		angels=get_angles(centers)
		
		#rels_true_vals
		rtv=np.array([0.6739707402391495, 1.1791006435157039, 0.7212493992710091])
		ang=np.array([47.66192794346128, 127.7808757695657, 52.26842599754377, 132.28877028942927])
		
		d_dst=np.linalg.norm(rtv-dists_rel)
		d_ang=np.linalg.norm(angels-ang)

		failed=d_dst>0.01 or d_ang>1.8
		return {"success":not failed,"d_dst":d_dst,"d_ang":d_ang}


	return {"success":False}

def get_contour_dict(cnt):
	M = cv2.moments(cnt)
	if M["m00"]<=0:#if contoure has no area
		return None
	#find center and draw in red
	cX = M["m10"] / M["m00"]
	cY = M["m01"] / M["m00"]
	
	#rotated rectangle
	rect = cv2.minAreaRect(cnt)
	box = cv2.boxPoints(rect)
	
	#true rectangle
	x,y,w,h = cv2.boundingRect(cnt)
	
	# Calculate circularity metrics
	area = cv2.contourArea(cnt)
	perimeter = cv2.arcLength(cnt, True)
	
	# Circularity: 4π * area / perimeter² (1.0 = perfect circle)
	circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
	
	# Extent: contour area / bounding rectangle area
	extent = area / (w * h) if (w * h) > 0 else 0
	
	# Solidity: contour area / convex hull area
	hull = cv2.convexHull(cnt)
	hull_area = cv2.contourArea(hull)
	solidity = area / hull_area if hull_area > 0 else 0
	
	# Aspect ratio of bounding rectangle
	aspect_ratio = w / h if h > 0 else 0

	c_dict={
			#"contour":cnt,
			"center":np.array([cX,cY]),
			#"rect_box":box,
			"center_rec":np.array([rect[0][0],rect[0][1]]),
			"true_rec":[x,y,w,h],
			"center_true_rec":np.array([x+0.5*w,y+0.5*h]),
			"area": area,
			"perimeter": perimeter,
			"circularity": circularity,
			"extent": extent,
			"solidity": solidity,
			"aspect_ratio": aspect_ratio
		}
	return c_dict

def filter_crosses_by_pos(crosses,center_method):
	#assumption that slide is close to be horizontal |* * ⁎ ⁎| we pick top 2 and bottom 2
	s_crosses=sorted(crosses,key=lambda x:x[center_method][1])
	top_crosses=sorted(s_crosses[:2],key=lambda x:x[center_method][0])
	bottom_crosses=sorted(s_crosses[-2:],key=lambda x:x[center_method][0])
	return top_crosses+bottom_crosses#top left, top right, bottom left, bottom right

def filter_contours_by_shape(cnt_dics, method="circularity", top_percent=0.2):
	"""
	Filter contours based on how disk-like they are.
	
	Args:
		cnt_dics: List of contour dictionaries
		method: "circularity", "combined", "extent", or "solidity"
		top_percent: Fraction of contours to keep (0.2 = top 20%)
	
	Returns:
		Filtered list of contour dictionaries
	"""
	if len(cnt_dics) == 0:
		return cnt_dics
	
	if method == "circularity":
		# Pure circularity metric (best for detecting circular shapes)
		key_func = lambda x: x["circularity"]
	elif method == "combined":
		# Combined metric: circularity * solidity * (1 - abs(aspect_ratio - 1))
		# This combines circularity, convexity, and square-ness
		key_func = lambda x: (x["circularity"] * x["solidity"] * 
							 (1 - abs(x["aspect_ratio"] - 1)) if x["aspect_ratio"] > 0 else 0)
	elif method == "extent":
		# How much of the bounding rectangle is filled
		key_func = lambda x: x["extent"]
	elif method == "solidity":
		# How much of the convex hull is filled
		key_func = lambda x: x["solidity"]
	else:
		raise ValueError(f"Unknown method: {method}")
	
	# Sort by the chosen metric (highest first)
	sorted_contours = sorted(cnt_dics, key=key_func, reverse=True)
	
	# Keep top percentage
	num_to_keep = max(1, int(len(sorted_contours) * top_percent))
	filtered_contours = sorted_contours[:num_to_keep]
	
	logger.info(f"Filtered {len(cnt_dics)} contours to {len(filtered_contours)} using method: {method}.")
	if len(filtered_contours) > 0:
		best_score = key_func(filtered_contours[0])
		worst_score = key_func(filtered_contours[-1])
		logger.info(f"{method.capitalize()} score range: {worst_score:.3f} to {best_score:.3f}.")

	return filtered_contours

def get_cross_kernel(factor=1.5,img_h=1500):
	#translate image h to kernel size 1500=70
	kernel_h = int(70 * img_h / 1500)
	cross_fill_len=kernel_h // 4 + (1 if kernel_h % 4 == 0 else 0)
	st= kernel_h // 2 - cross_fill_len//2
	cross_kernel=np.ones((kernel_h,kernel_h), np.uint8)
	cross_kernel=cross_kernel*-1*factor
	cross_kernel[..., [st+i for i in range(cross_fill_len)]] = 1
	cross_kernel[[st+i for i in range(cross_fill_len)], ...] = 1
	return cross_kernel

def cleare_non_crosses_areas_by_estimation(img,bg=np.zeros_like):
	min_top=int(img.shape[0]*0)
	max_top=int(img.shape[0]*0.15)
	min_bottom=int(img.shape[0]*0.85)
	max_bottom=img.shape[0]
	top_left_col_min=int(img.shape[1]*0.05)
	top_left_col_max=int(img.shape[1]*0.6)
	bottom_right_col_min=int(img.shape[1]*0.4)
	bottom_right_col_max=int(img.shape[1]*0.95)
 
	#paste top left rectangle and bottom right rectangle to a new zeroed image
	cleared_img=bg(img)
	cleared_img[min_top:max_top, top_left_col_min:top_left_col_max] = img[min_top:max_top, top_left_col_min:top_left_col_max]
	cleared_img[min_bottom:max_bottom, bottom_right_col_min:bottom_right_col_max] = img[min_bottom:max_bottom, bottom_right_col_min:bottom_right_col_max]
	return cleared_img

def pre_process_m1(img_path, kernel_factor=2.5):
	img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
	gray_f32 = img.astype(np.float32) / 255.0
	clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(16, 16))
	boost = clahe.apply((gray_f32 * 255).astype(np.uint8)) 
	#invert colors
	inv_img = (255-boost)
	
	#apply convelution
	return cv2.filter2D(inv_img, -1, cv2.flip(get_cross_kernel(factor=kernel_factor,img_h=img.shape[0]), -1), borderType=cv2.BORDER_CONSTANT)

def pre_process_m2(img_path, kernel_factor=2.5,blockSize=71,C=3):
	gray= cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
	gray=cleare_non_crosses_areas_by_estimation(gray,bg=np.ones_like)
	clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
	enh = clahe.apply(gray)

	smooth = cv2.bilateralFilter(enh, d=9, sigmaColor=75, sigmaSpace=75)
	# smooth = cv2.GaussianBlur(enh, (9, 9), 0)
	
	th = cv2.adaptiveThreshold(
		smooth, 255,
		cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
		blockSize=blockSize, C=C
	)
	

	k = get_cross_kernel(factor=kernel_factor,img_h=th.shape[0])
	cross_kernel = cv2.flip(k, -1)

	res=cv2.filter2D(th, -1, cross_kernel, borderType=cv2.BORDER_CONSTANT)
	res=cleare_non_crosses_areas_by_estimation(res)
	cv2.imwrite("res.png", res)
	return res

def img_resize(img_path, target_h=1500):
	img = cv2.imread(img_path)
	h, w = img.shape[:2]
	n_h= int(target_h)
	n_w= round(target_h * w / h)
	img = cv2.resize(img, (n_w, n_h), interpolation=cv2.INTER_AREA)
	#add to a subdir shrinked
	dir_path = os.path.dirname(img_path)
	subdir = os.path.join(dir_path, "shrinked")
	os.makedirs(subdir, exist_ok=True)
	n_path = os.path.join(subdir, os.path.basename(img_path))
	cv2.imwrite(n_path, img)
	return n_path,h,w, n_h, n_w

def scale_point(point, orig_h, orig_w, new_h, new_w):
	scale_x = orig_w/new_w
	scale_y = orig_h/new_h
	return np.array([point[0] * scale_x, point[1] * scale_y])

def get_crosses(img_path,pre_process_m=pre_process_m1,kernel_factor=1.5,filter_by_shape=False):
	res= pre_process_m(img_path, kernel_factor=kernel_factor)
	
	#get only white areas
	shapeMask = cv2.inRange(res, np.array([254]),  np.array([255]))
	# find the contours in the mask
	cnts,_ = cv2.findContours(
		shapeMask, 
		cv2.RETR_EXTERNAL, #get only orphan contours
		cv2.CHAIN_APPROX_SIMPLE  #saves minimal points so we can mean them later
	)
	cnt_dics=[]
	for c in cnts:
		dic=get_contour_dict(c)
		if dic is not None:
			cnt_dics.append(dic)

	
	

	logger.info(f"Found {len(cnt_dics)} contours.")
	if filter_by_shape:
		# Use the new circularity-based filtering to get the top 20% most disk-like contours
		cnt_dics = filter_contours_by_shape(cnt_dics, method="circularity", top_percent=0.2)
	

	#select 4 choose len(cnt_dics)
	good_sets=[]
	sub_sets=list(itertools.combinations(range(len(cnt_dics)), 4))
	
	
	for sub_set in sub_sets:
		sub_potential_crosses=[cnt_dics[i] for i in sub_set]
		crosses=filter_crosses_by_pos(sub_potential_crosses,METHOD)
		test_res=test_if_crosses(crosses,c_key=METHOD)
		if test_res["success"]:
			test_res["crosses"]=crosses
			good_sets.append(test_res)
	if len(good_sets)==0:
		return None
	
	#get best by angles
	min_val_ang_res=min(good_sets,key=lambda x:x["d_ang"])
	# logger.info(f"crosses:{min_val_ang_res['crosses']}")
	return min_val_ang_res["crosses"]

def get_crosses_extensive(img_path, shrink_size=1500):
	logger.info(f"Starting old fiducial detection")
	if shrink_size:        
		img_path,orig_h,orig_w,new_h,new_w=img_resize(img_path,target_h=shrink_size)
		logger.info(f"Resized image to {new_h}x{new_w} from original {orig_h}x{orig_w}.")
  
	for m in [(pre_process_m1,False), (pre_process_m2,True)]:
		logger.info(f"Trying method: {m[0].__name__} for finding crosses...")
		for fact in [1.5,2,2.2]:
			res=get_crosses(img_path,pre_process_m=m[0],kernel_factor=fact,filter_by_shape=m[1])
			checked=res is not None
			if checked:
				if shrink_size:
					# logger.info(f"original crosses: {res}")
					for c in res:
						c["center"]=scale_point(c["center"], orig_h, orig_w, new_h, new_w)
						c["center_rec"]=scale_point(c["center_rec"], orig_h, orig_w, new_h, new_w)
						c["center_true_rec"]=scale_point(c["center_true_rec"], orig_h, orig_w, new_h, new_w)
						x,y,w,h =c['true_rec']
						c["true_rec"]=[int(x*orig_w/new_w),int(y*orig_h/new_h),int(w*orig_w/new_w),int(h*orig_h/new_h)]
					# logger.info(f"resized crosses: {res}")


				logger.info(f"Found crosses with method {m[0].__name__} and factor {fact}.")
				# logger.info(f"offset")
				# res[0]["center"]+=[-4, 0]#offset for the center of the rectangle
				# res[1]["center"]+=[-4, -2]
				# res[2]["center"]+=[-6, 3]
				# res[3]["center"]+=[-11, 0]
				# logger.info(f"Crosses found: {res[0]['center']} {res[1]['center']} {res[2]['center']} {res[3]['center']}")
				points=[r['center'] for r in res]
				return points
	return None        

def test_crosses(paths):
	tot=0
	for slide in paths:
		res=get_crosses_extensive(slide)
		checked=res is not None
		if checked:        
			tot+=1
		else:
			logger.warning(f"Failed to process: {slide}")
	# print(f"{tot}/{len(paths)}->{100*tot/len(paths):.4f}%")			
	return tot/len(paths)

def clean_mask_with_crosses(mask,cross_res,template_cross_centers, template_setting):
    mask=mask.copy()
    for c in cross_res:
        mask = cv2.circle(mask, (int(c[0]), int(c[1])), radius=60, color=255, thickness=-1)
    return mask