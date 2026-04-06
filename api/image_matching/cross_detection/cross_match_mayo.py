################################################################
#################### image_matching (2.0.1) ####################
################################################################

import numpy as np
import cv2
import itertools

METHODS=["center","center_rec","center_true_rec"]
METHOD=METHODS[2]

def test_if_crosses(cnts,c_key="center"):
	if len(cnts)==4:
		centers=[]
		for i in range(len(cnts)):
			c=cnts[i]
			center=(int(c["center"][0]), int(c[c_key][1]))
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

		failed=d_dst>0.01 or d_ang>0.75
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

	c_dict={
			#"contour":cnt,
			"center":np.array([cX,cY]),
			#"rect_box":box,
			"center_rec":np.array([rect[0][0],rect[0][1]]),
			"true_rec":[x,y,w,h],
			"center_true_rec":np.array([x+0.5*w,y+0.5*h])
		}
	return c_dict

def filter_crosses_by_pos(crosses,center_method):
	#assumption that slide is close to be horizontal |* * ⁎ ⁎| we pick top 2 and bottom 2
	s_crosses=sorted(crosses,key=lambda x:x[center_method][1])
	top_crosses=sorted(s_crosses[:2],key=lambda x:x[center_method][0])
	bottom_crosses=sorted(s_crosses[-2:],key=lambda x:x[center_method][0])
	return top_crosses+bottom_crosses#top left, top right, bottom left, bottom right

def get_cross_kernel(factor=1.5):
	cross_kernel=np.ones((70,70), np.uint8)
	cross_kernel=cross_kernel*-1*factor
	cross_kernel[..., [26+i for i in range(18)]] = 1
	cross_kernel[[26+i for i in range(18)], ...] = 1
	return cross_kernel

def get_crosses(img_path,kernel_factor=1.5):
	img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
	#invert colors
	img = (255-img)
	#apply convelution
	res=cv2.filter2D(img, -1, cv2.flip(get_cross_kernel(factor=kernel_factor), -1), borderType=cv2.BORDER_CONSTANT)
	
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
	return min_val_ang_res["crosses"]

def get_crosses_extensive(img_path):
	for fact in [1.5,2,2.2]:
		res=get_crosses(img_path,kernel_factor=fact)
		checked=res is not None
		if checked:
			return res
	return None        

def test_crosses(paths):
	tot=0
	for slide in paths:
		res=get_crosses_extensive(slide)
		checked=res is not None
		if checked:        
			tot+=1
		else:
			print(f"Faild:{slide} ")	
	# print(f"{tot}/{len(paths)}->{100*tot/len(paths):.4f}%")			
	return tot/len(paths)